# 多模态推理 Infra 学习指南

本项目用同一个固定 PNG 图文请求贯穿“Qwen-VL 原生模型 → 不使用服务引擎的生成 → 从问题推导 vLLM → vLLM 完整架构 → CUDA/Ascend 后端 → 性能判断与排障”。模型结构、引擎机制和设备实现是三个独立边界：先看清模型每层输入输出，再理解引擎为并发、缓存和服务化解决什么问题，最后判断后端如何承载这些机制。Part 2 的原生模型路径只做一次 forward 并停在 logits/KV；Part 3 才定义从 raster、processor、Prefill 到多步 Decode 和最终文本的完整 cached generation trace。

开始前请先看[版本基线](reference/version-baseline.md)、[固定请求与张量基线](reference/tensor-shapes.md)和[验证状态](#验证与证据)。每章遵守[内容契约](reference/content-contract.md)，版本敏感断言可在[来源登记表](reference/source-registry.md)回溯。

## 学习地图

```mermaid
flowchart LR
    A[01 基础与测量] --> B[02 Qwen-VL 原生模型]
    B --> C[03 原生生成]
    C --> D[04 从问题到 vLLM]
    D --> E[05 vLLM 架构]
    E --> F[06 GPU 与 Ascend 后端]
    F --> G[07 性能与故障处理]
```

### 01 基础与测量

1. [系统分层：模型、引擎、后端与硬件](textbook/01-foundations/01-system-layers.md)
2. [请求、Token、Batch 与 Cache block](textbook/01-foundations/02-request-and-token-model.md)
3. [Prefill、Decode 与观测时间线](textbook/01-foundations/03-prefill-and-decode.md)
4. [TTFT、ITL、TPOT、吞吐与 Goodput](textbook/01-foundations/04-performance-metrics.md)

### 02 Qwen-VL 原生模型

1. [输入处理与多模态占位](textbook/02-qwen-vl-native-model/01-input-processor.md)
2. [视觉编码器与 Patch Merger](textbook/02-qwen-vl-native-model/02-vision-encoder.md)
3. [模态融合与 MRoPE](textbook/02-qwen-vl-native-model/03-modality-fusion-and-mrope.md)
4. [语言 Decoder：GQA、MLP、RMSNorm 与 LM Head](textbook/02-qwen-vl-native-model/04-language-decoder.md)
5. [固定请求的单次 Forward 张量追踪](textbook/02-qwen-vl-native-model/05-end-to-end-tensor-trace.md)
6. [Qwen2.5-VL 到 Qwen3/3.5/3.6 的证据化演进](textbook/02-qwen-vl-native-model/06-qwen-version-evolution.md)

### 03 不使用服务引擎的原生生成

1. [一次 Forward 与完整生成的边界](textbook/03-native-generation/01-forward-vs-generation.md)
2. [全序列重算的自回归循环](textbook/03-native-generation/02-naive-autoregressive-loop.md)
3. [Greedy、Temperature、Top-k 与 Top-p](textbook/03-native-generation/03-sampling.md)
4. [KV Cache 的形状、更新和读取](textbook/03-native-generation/04-kv-cache.md)
5. [Prefill/Decode、静态 Batch 与局限](textbook/03-native-generation/05-prefill-decode-and-batching.md)

### 04 从问题推导 vLLM

1. [朴素生成暴露的服务需求](textbook/04-from-problems-to-vllm/01-serving-requirements.md)
2. [静态 Batch 到 Continuous Batching](textbook/04-from-problems-to-vllm/02-static-to-continuous-batching.md)
3. [连续 KV 到 Paged KV](textbook/04-from-problems-to-vllm/03-from-contiguous-to-paged-kv.md)
4. [Chunked Prefill、Token Budget 与 Prefix Cache](textbook/04-from-problems-to-vllm/04-prefill-scheduling-and-prefix-reuse.md)
5. [多模态缓存与分布式问题](textbook/04-from-problems-to-vllm/05-multimodal-and-distributed-problems.md)

### 05 vLLM v0.18.0 完整架构

1. [进程、组件与 uni/mp 执行边界](textbook/05-vllm-architecture/01-processes-and-components.md)
2. [请求生命周期与 Scheduler](textbook/05-vllm-architecture/02-request-lifecycle-and-scheduler.md)
3. [KVCacheManager、BlockPool 与 block table](textbook/05-vllm-architecture/03-kv-cache-manager.md)
4. [Model Runner、Worker 与 Executor](textbook/05-vllm-architecture/04-model-runner-and-workers.md)
5. [多模态 Processor/IPC Cache 与 Encoder Cache](textbook/05-vllm-architecture/05-multimodal-execution.md)
6. [Sampling、输出处理与流式返回](textbook/05-vllm-architecture/06-sampling-and-output.md)
7. [分布式、编译、图捕获与量化](textbook/05-vllm-architecture/07-distributed-compile-and-quantization.md)
8. [可观测性、失败传播与版本演进](textbook/05-vllm-architecture/08-observability-failure-and-version-evolution.md)

### 06 NVIDIA GPU 与 Ascend NPU 后端

1. [共享执行契约与两套软件栈](textbook/06-gpu-and-ascend-backends/01-execution-stack-overview.md)
2. [NVIDIA CUDA、Triton、CUDA Graph 与 NCCL](textbook/06-gpu-and-ascend-backends/02-nvidia-cuda-path.md)
3. [Ascend、torch_npu、CANN、ACLGraph 与 HCCL](textbook/06-gpu-and-ascend-backends/03-ascend-cann-path.md)
4. [vLLM-Ascend 的平台、Worker、Runner 与调度覆盖](textbook/06-gpu-and-ascend-backends/04-vllm-ascend-adaptation.md)
5. [GPU→NPU 可迁移边界与 910B/“910C”核验](textbook/06-gpu-and-ascend-backends/05-portability-boundaries.md)

### 07 性能工程与故障处理

1. [可复现 Benchmark 方法](textbook/07-performance-and-troubleshooting/01-benchmark-methodology.md)
2. [延迟、吞吐、并发、Goodput 与内存](textbook/07-performance-and-troubleshooting/02-latency-throughput-memory.md)
3. [输入、调度、计算、访存与通信瓶颈分类](textbook/07-performance-and-troubleshooting/03-bottleneck-classification.md)
4. [业务场景优化决策与 GPU→NPU 验证](textbook/07-performance-and-troubleshooting/04-scenario-decisions.md)
5. [TTFT、TPOT、OOM、卡间不均与精度异常 Runbook](textbook/07-performance-and-troubleshooting/05-incident-runbook.md)

## 两条阅读路线

顺序学习路线适合建立完整心智模型：按 01→07 依次阅读；每篇先读章节图，再用[公式表](reference/formulas.md)和[术语表](reference/glossary.md)复算，最后运行章节“实验”。不要从 vLLM 组件名反推模型结构；Part 2 的输出边界是 logits/KV，Part 3 才加入生成策略，Parts 4–5 再加入服务编排。

事故检索路线从证据倒推责任层：

1. 从[事故 Runbook](textbook/07-performance-and-troubleshooting/05-incident-runbook.md)按症状收集同一窗口、同一测量面的事件。
2. 回到[指标规范](reference/metrics.md)确认 TTFT/ITL/TPOT/E2E、吞吐、Goodput 和 undefined 样本口径。
3. 用[瓶颈分类](textbook/07-performance-and-troubleshooting/03-bottleneck-classification.md)锁定最早出现异常的阶段，再按[工具地图](reference/tool-map.md)取证。
4. 若异常在设备、graph、通信或内存，进入[后端总览](textbook/06-gpu-and-ascend-backends/01-execution-stack-overview.md)并选择 CUDA 或 Ascend 分支。
5. 若异常在请求状态、Token budget、KV block、多模态 cache 或输出，回溯对应的[vLLM 架构章节](textbook/05-vllm-architecture/01-processes-and-components.md)。
6. 若 GPU/NPU 都在同一张量边界出现数值或 shape 差异，回到[端到端原生张量追踪](textbook/02-qwen-vl-native-model/05-end-to-end-tensor-trace.md)，不要先归因于调度器。

常见症状也可直接进入案例：[TTFT 高](cases/ttft-high.md)、[TPOT 高](cases/tpot-high.md)、[KV/OOM](cases/kv-oom.md)、[GPU/NPU 差异](cases/gpu-npu-divergence.md)。

## 实验入口

- 固定请求、可重建 raster 与纯公式：[canonical_request.py](labs/common/canonical_request.py)、[render_canonical_raster.py](tools/render_canonical_raster.py)、[shape_math.py](labs/common/shape_math.py)
- 原生模型逐层追踪：[trace_qwen_vl.py](labs/model_trace/trace_qwen_vl.py)
- 固定 Qwen2.5-VL 完整生成：[run_canonical_qwen.py](labs/native_generation/run_canonical_qwen.py)、[qwen2_5_vl.py](labs/native_generation/qwen2_5_vl.py)
- 通用教学生成与采样：[generate.py](labs/native_generation/generate.py)、[sampling.py](labs/native_generation/sampling.py)
- 调度与 KV 机制模拟：[simulator.py](labs/scheduling_simulator/simulator.py)
- CUDA/Ascend 安全环境探针：[probe.py](labs/backend_probe/probe.py)
- 原始事件 schema 与指标聚合：[schema.py](labs/benchmark/schema.py)、[summarize.py](labs/benchmark/summarize.py)

## 验证与证据

| 状态 | 含义 |
| --- | --- |
| `Verified` | 已在所声明的环境实际运行，并保留了足以复现的记录。 |
| `Syntax/Logic Checked` | 已完成语法、静态、CPU 单元测试或小规模逻辑验证，或成功实验未命中完整 pinned baseline；不能外推为目标加速器结果。 |
| `Hardware Required` | 必须在指定 GPU/NPU、软件兼容行和工作负载上验证；不得填入推测性能。 |

第一版包含 **38 章、70 张教材 Mermaid 图、7 组实验入口和 4 个排障案例**。本地 CPU 验收环境为 Python `3.12.10`：`135 passed, 7 skipped`，文档契约验证 `38 chapters`；7 个 skip 均来自本环境未安装 PyTorch 的 sampling 可选测试。CUDA/NPU 与真实 Qwen 权重路径未在此次验收中执行，仍按章节标为 `Hardware Required`。以上只证明仓库逻辑与文档结构。环境组合与 910B/“910C”边界见[兼容矩阵](reference/compatibility-matrix.md)。

本地复核环境要求 Python `3.11+` 与 `uv`。`uv.lock` 使用默认 PyPI registry；先从 lock 创建/同步环境，再始终使用该环境中的解释器：

```bash
uv sync --frozen --group dev
uv run --frozen python -m pytest -q
uv run --frozen python tools/check_docs.py
uv run --frozen python tools/render_canonical_raster.py \
  --output assets/samples/canonical-vlm-scene.png --check
```

真实权重闭环为 **Hardware Required**。先在与目标设备兼容、已安装 PyTorch、Accelerate 与 Transformers `5.9.0` 的独立 `.qwen-venv` 中准备 pinned 权重，再执行；本仓库不会自动下载权重，也没有运行或伪造该命令的数值结果：

```bash
.qwen-venv/bin/python -m labs.native_generation.run_canonical_qwen \
  --root . \
  --model Qwen/Qwen2.5-VL-7B-Instruct \
  --revision cc594898137f460bfe9f0759e9844b3ce807cfb5 \
  --device auto \
  --output canonical-generation.json
```

发布性能结果前，必须同时填写[版本基线](reference/version-baseline.md)、[指标记录模板](reference/metrics.md)和对应的 `quality_rule_id`；没有目标硬件证据时保留 `Hardware Required`。
