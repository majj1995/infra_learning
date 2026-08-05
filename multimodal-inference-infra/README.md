# 多模态推理 Infra 学习指南

本项目以一次多模态请求在推理系统中完成服务的依赖顺序组织教材。每个章节遵守[内容契约](reference/content-contract.md)，来源进入[来源登记表](reference/source-registry.md)，实测环境进入[版本基线](reference/version-baseline.md)。

## 七部分依赖路径

```mermaid
flowchart LR
    A[01 服务上下文] --> B[02 请求入口]
    B --> C[03 模型执行]
    C --> D[04 内存与缓存]
    D --> E[05 调度与并行]
    E --> F[06 分布式服务]
    F --> G[07 可观测性与故障处理]
```

1. [01 服务上下文](chapters/01-serving-context.md)
2. [02 请求入口](chapters/02-request-ingress.md)
3. [03 模型执行](chapters/03-model-execution.md)
4. [04 内存与缓存](chapters/04-memory-and-cache.md)
5. [05 调度与并行](chapters/05-scheduling-and-parallelism.md)
6. [06 分布式服务](chapters/06-distributed-serving.md)
7. [07 可观测性与故障处理](chapters/07-observability-and-incident-response.md)

## 阅读路线

- 顺序学习：按上面的 01 → 07 阅读，先建立请求全景，再进入执行、资源和运维层。
- 事故检索：从 [07 可观测性与故障处理](chapters/07-observability-and-incident-response.md) 定位现象，回溯至 [05 调度与并行](chapters/05-scheduling-and-parallelism.md)、[04 内存与缓存](chapters/04-memory-and-cache.md)、[03 模型执行](chapters/03-model-execution.md)，再检查 [02 请求入口](chapters/02-request-ingress.md)。

## 固定验证状态

| 状态 | 含义 |
| --- | --- |
| `Draft` | 已规划或初稿，尚未完成结构与逻辑检查。 |
| `Syntax/Logic Checked` | 文档结构、代码/伪代码语法与推理链已经人工检查。 |
| `Runtime/Hardware Validated` | 已在记录的运行时与硬件环境中复现实验或观测结果。 |

## 构建积压

截至本骨架提交时，文档校验器预期仅报告以下七个尚未创建的教材章节：

- `chapters/01-serving-context.md: file is missing`
- `chapters/02-request-ingress.md: file is missing`
- `chapters/03-model-execution.md: file is missing`
- `chapters/04-memory-and-cache.md: file is missing`
- `chapters/05-scheduling-and-parallelism.md: file is missing`
- `chapters/06-distributed-serving.md: file is missing`
- `chapters/07-observability-and-incident-response.md: file is missing`
