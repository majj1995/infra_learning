# 版本基线

本表只记录实测或来源可追溯的环境值。当前任务不推断任何版本、驱动或硬件信息。

| 项目 | 记录值 |
| --- | --- |
| 模型修订版本 | 待记录（未验证） |
| 推理框架 | vLLM `v0.18.0`；tag commit `bcf2be96120005e9aea171927f85055a6a5c0cf6`（官方 release、tag 源码与版本文档已交叉核对，访问日期 2026-08-05） |
| vLLM 架构口径 | 当前：V1；历史：V0 仅作版本演进对照。canonical `DP=TP=PP=1` 且 backend 未设时 `distributed_executor_backend="uni"`，wrapper/worker/runner 在 `EngineCoreProc` 内直调。backend 未设且 `world_size_across_dp=TP×PP×DP>1` 时进默认选择（纯 DP 也触发）：初值 `mp`，TPU XLA SPMD 可 `uni`，Ray 条件可 `ray`，CUDA 多节点保持 `mp`；显式 `uni/mp/ray/external_launcher`/自定义 class 绕过默认选择。只有最终 `mp` 才有 `MultiprocExecutor` worker rank 进程/collective RPC。`VLLM_USE_V2_MODEL_RUNNER=False`，默认用旧 `GPUModelRunner` 及 `worker/block_table.py`，V2 仅 opt-in |
| NVIDIA CUDA 分析行 | vLLM `0.18.0`、PyTorch `2.10.0`、CUDA Toolkit `12.9.1`；NCCL `2.27.7` 作为有 CUDA 12.9 官方兼容证据的分析基线（实际 wheel 版本待探针/目标环境核验）；Nsight Systems `2025.3` 作为分析工具，Toolkit 12.9.1 随附版本为 `2025.1.3.140` |
| Ascend release-specific 部署行 | vLLM/vLLM-Ascend `0.18.0`（plugin commit `e18643f`）、PyTorch `2.9.0`、`torch-npu 2.9.0.post2`、CANN/NNAL `9.0.0`；latest versioning-policy 表存在 CANN `8.5.1`/不同 torch-npu build 冲突，本教材不混装并以版本化安装页为准 |
| Ascend 硬件口径 | A2 构建示例为 `SOC_VERSION=ascend910b1`；A3 为 `SOC_VERSION=ascend910_9391` 且使用 `v0.18.0-a3` image。后者只证明该版本页的 A3/SoC 行，不外推到所有用户口径“910C”变体 |
| 驱动/运行时 | 待记录（未验证） |
| 硬件 | 待记录（未验证） |
| 源码/文档验证状态 | `Syntax/Logic Checked` |
| 硬件验证状态 | `Hardware Required` |
