# 版本基线

本表只记录实测或来源可追溯的环境值。当前任务不推断任何版本、驱动或硬件信息。

第一版的版本敏感源码口径固定为 Qwen2.5-VL checkpoint `cc594898…`、Transformers `v5.9.0`、vLLM `v0.18.0@bcf2be9…` 与 vLLM-Ascend `v0.18.0@e18643f…`。若更换任一 revision，应先复制本表形成新的实验记录，再逐项复核[来源登记表](source-registry.md)、[张量形状](tensor-shapes.md)和[兼容矩阵](compatibility-matrix.md)，不能就地覆盖旧结果。

| 项目 | 记录值 |
| --- | --- |
| 教材模型修订版本 | `Qwen/Qwen2.5-VL-7B-Instruct@cc594898137f460bfe9f0759e9844b3ce807cfb5`；配置/源码 `Syntax/Logic Checked`，权重执行 `Hardware Required` |
| 固定原生生成闭环 | `canonical-vlm-scene.png` identity/SHA-256、Qwen2.5-VL-only adapter、cached state/result/trace schema 已由 deterministic fake model/processor 做 `Syntax/Logic Checked`；真实 processor grid、Token IDs/text、GPU/NPU 性能均为 `Hardware Required` |
| 推理框架 | vLLM `v0.18.0`；tag commit `bcf2be96120005e9aea171927f85055a6a5c0cf6`（官方 release、tag 源码与版本文档已交叉核对，访问日期 2026-08-05） |
| vLLM 架构口径 | 当前：V1；历史：V0 仅作版本演进对照。canonical `DP=TP=PP=1` 且 backend 未设时 `distributed_executor_backend="uni"`，wrapper/worker/runner 在 `EngineCoreProc` 内直调。backend 未设且 `world_size_across_dp=TP×PP×DP>1` 时进默认选择（纯 DP 也触发）：初值 `mp`，TPU XLA SPMD 可 `uni`，Ray 条件可 `ray`，CUDA 多节点保持 `mp`；显式 `uni/mp/ray/external_launcher`/自定义 class 绕过默认选择。只有最终 `mp` 才有 `MultiprocExecutor` worker rank 进程/collective RPC。`VLLM_USE_V2_MODEL_RUNNER=False`，默认用旧 `GPUModelRunner` 及 `worker/block_table.py`，V2 仅 opt-in |
| NVIDIA CUDA 分析行 | vLLM `0.18.0`、PyTorch `2.10.0`、CUDA Toolkit `12.9.1`；NCCL `2.27.7` 作为有 CUDA 12.9 官方兼容证据的分析基线（实际 wheel 版本待探针/目标环境核验）；Nsight Systems `2025.3` 作为分析工具，Toolkit 12.9.1 随附版本为 `2025.1.3.140` |
| Ascend `v0.18.0` 默认运行线 | vLLM/vLLM-Ascend `0.18.0`（plugin commit `e18643f`）、PyTorch `2.9.0`、CANN `8.5.1`、`torch-npu 2.9.0.post1+git4c901a4`、`triton-ascend 3.2.0.dev20260322`；release notes 未 pin 默认线 NNAL，故该行仍有 **NNAL unresolved**，不称完整可复现 |
| Ascend `v0.18.0` CANN 9.0 升级线 | CANN `9.0.0`、`torch-npu 2.9.0.post2`、`triton-ascend 3.2.1` 必须同步选择；版本化安装页另 pin PyTorch `2.9.0`、NNAL `9.0.0`。tag build-system 的 `torch-npu==2.9.0` / `triton-ascend==3.2.0` 与两条运行线均冲突，不能混装 |
| Ascend scheduler 口径 | 默认复用 upstream scheduler；`recompute_scheduler_enable` 启用时用 `RecomputeSchedulerConfig` 覆盖 scheduler config；dynamic-batch SLO 非 `-1` 时选择 `vllm_ascend.core.scheduler_dynamic_batch.SchedulerDynamicBatch` |
| Ascend 硬件口径 | Atlas A2 构建示例为 `SOC_VERSION=ascend910b1`；Atlas A3 为 `SOC_VERSION=ascend910_9391` 且使用 `v0.18.0-a3` image。官方页面没有建立“910C”到 A3/该 SoC 的映射；只提供“910C”时标记 unknown，取得 exact product/SOC 后再选 image/SOC_VERSION |
| 驱动/运行时 | 待记录（未验证） |
| 硬件 | 待记录（未验证） |
| 源码/文档验证状态 | `Syntax/Logic Checked` |
| 硬件验证状态 | `Hardware Required` |

## 第一版仓库验收快照

| 验收对象 | 环境/结果 | 状态边界 |
| --- | --- | --- |
| Python 单元测试 | Python `3.12.10`；`135 passed, 7 skipped` | `Verified` 仅表示 CPU/local 测试运行；7 个 skip 均因本环境未安装 PyTorch，来自 sampling 可选测试；真实 Qwen 权重未运行 |
| 文档契约 | `uv run --frozen python tools/check_docs.py`；`validated 38 chapters` | `Verified` 仅表示结构、图数、全部本地 Markdown 文件/锚点链接与状态字段通过 |
| NVIDIA CUDA | 当前安全探针未发现设备 | `Hardware Required` |
| Ascend NPU | 当前安全探针未发现设备 | `Hardware Required` |

此次验收没有执行 CUDA/NPU 路径；因此“测试通过”不能升级模型权重执行、CUDA kernel、ACLGraph、NCCL/HCCL 或性能数字的状态。每份外部实验报告仍需记录完整模型 revision、容器/image digest、驱动/固件、设备精确型号和 workload。
