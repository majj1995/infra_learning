# 版本基线

本表只记录实测或来源可追溯的环境值。当前任务不推断任何版本、驱动或硬件信息。

| 项目 | 记录值 |
| --- | --- |
| 模型修订版本 | 待记录（未验证） |
| 推理框架 | vLLM `v0.18.0`；tag commit `bcf2be96120005e9aea171927f85055a6a5c0cf6`（官方 release、tag 源码与版本文档已交叉核对，访问日期 2026-08-05） |
| vLLM 架构口径 | 当前：V1；历史：V0 仅作版本演进对照。canonical `DP=TP=PP=1` 且 backend 未设时 `distributed_executor_backend="uni"`，wrapper/worker/runner 在 `EngineCoreProc` 内直调。backend 未设且 `world_size_across_dp=TP×PP×DP>1` 时进默认选择（纯 DP 也触发）：初值 `mp`，TPU XLA SPMD 可 `uni`，Ray 条件可 `ray`，CUDA 多节点保持 `mp`；显式 `uni/mp/ray/external_launcher`/自定义 class 绕过默认选择。只有最终 `mp` 才有 `MultiprocExecutor` worker rank 进程/collective RPC。`VLLM_USE_V2_MODEL_RUNNER=False`，默认用旧 `GPUModelRunner` 及 `worker/block_table.py`，V2 仅 opt-in |
| 驱动/运行时 | 待记录（未验证） |
| 硬件 | 待记录（未验证） |
| 源码/文档验证状态 | `Syntax/Logic Checked` |
| 硬件验证状态 | `Hardware Required` |
