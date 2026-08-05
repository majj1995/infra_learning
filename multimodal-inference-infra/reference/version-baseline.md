# 版本基线

本表只记录实测或来源可追溯的环境值。当前任务不推断任何版本、驱动或硬件信息。

| 项目 | 记录值 |
| --- | --- |
| 模型修订版本 | 待记录（未验证） |
| 推理框架 | vLLM `v0.18.0`；tag commit `bcf2be96120005e9aea171927f85055a6a5c0cf6`（官方 release、tag 源码与版本文档已交叉核对，访问日期 2026-08-05） |
| vLLM 架构口径 | 当前：V1 多进程架构；历史：V0 仅作版本演进对照。canonical GPU path 使用 v0.18.0 默认的 `GPUModelRunner`；`VLLM_USE_V2_MODEL_RUNNER=False`，不把 opt-in V2 路径混入主调用链 |
| 驱动/运行时 | 待记录（未验证） |
| 硬件 | 待记录（未验证） |
| 源码/文档验证状态 | `Syntax/Logic Checked` |
| 硬件验证状态 | `Hardware Required` |
