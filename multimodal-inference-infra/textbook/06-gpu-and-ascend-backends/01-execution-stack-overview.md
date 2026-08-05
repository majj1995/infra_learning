# 执行栈总览：从模型调用到加速器

## 学习目标

- 把一次 vLLM 模型执行拆成框架、图编译、算子、运行时、通信、内存和硬件七层。
- 分清 vLLM Core 的共享语义与 CUDA、CANN 后端的替换点。
- 用版本证据和探针结果约束“可以迁移”的范围，不把 API 相似误写成性能等价。

## 为什么存在

`model(...)` 只是上层入口。真正落到设备时，至少发生了张量准备、算子分派、图选择、异步入队、设备内存访问和可能的跨 rank 集合通信。CUDA 与 CANN 都能承载这些职责，但对象名、运行时 API、图捕获条件、通信库和观测工具并不相同。

本章采用三条边界：调度输出和 KV block 身份属于共享的 vLLM Core；worker、model runner、attention backend、graph wrapper 与 device communicator 是后端替换点；kernel、stream、allocator 和 collective 的真实行为只能由对应设备上的 trace 证明。

## 输入

共同输入是一次 `SchedulerOutput`、已装载权重、输入 token/多模态 embedding、block table 与采样参数。后端还需要设备可见性、软件版本、设备名称和并行拓扑等环境事实。仓库中的[后端探针](../../labs/backend_probe/probe.py)只采集设备可见性、框架/部分运行时版本、设备名称与安全 notes；它不探测 DP/TP/PP 拓扑、compile/graph 或量化 capability，也不会枚举环境变量、路径、主机名或序列号。

## 计算过程

### 七层对照

| 层 | NVIDIA 路径 | Ascend 路径 | 可共享的语义 |
| --- | --- | --- | --- |
| vLLM Core | upstream scheduler、KV metadata、executor | 默认复用 upstream scheduler；recompute → `RecomputeSchedulerConfig`，dynamic-batch SLO → `SchedulerDynamicBatch` | 默认路径共享请求进度、token budget、block identity；可选 overlay 需单独验证 |
| 后端适配 | `GPUWorker` / `GPUModelRunner` | `NPUPlatform` / `NPUWorker` / `NPUModelRunner` | worker 接口与执行契约 |
| 框架与分派 | PyTorch CUDA | PyTorch + `torch_npu` PrivateUse1 | 张量/模块接口；不等于算子覆盖相同 |
| 图与编译 | `torch.compile`、CUDA Graph | `AscendCompiler`、fusion pass、ACLGraph | “编译或回退”的控制意图 |
| 算子与运行时 | CUDA kernel、CUDA Runtime、stream | Ascend 算子/自定义算子、CANN `aclrt`、stream | 异步提交与同步点概念 |
| 通信 | NCCL collective | HCCL collective | rank 集合和 collective 数学语义 |
| 内存与硬件 | CUDA allocator、HBM、NVIDIA GPU | NPU allocator/CANN、HBM、Atlas A2/A3 | KV block 逻辑身份；物理布局不保证相同 |

### 兼容基线

本教材固定到 vLLM `v0.18.0`，但两个设备栈不能共用一行依赖：官方 vLLM CUDA wheel 基线使用 PyTorch `2.10.0`、CUDA `12.9.1`；vLLM-Ascend release notes 的默认线是 CANN `8.5.1`、`torch-npu 2.9.0.post1+git4c901a4`、`triton-ascend 3.2.0.dev20260322`，升级 CANN `9.0.0` 时必须同步选择 `torch-npu 2.9.0.post2` 和 `triton-ascend 3.2.1`，版本化安装页再为该升级线指定 PyTorch/NNAL `2.9.0`/`9.0.0`。tag build-system 仍 pin 不同依赖，默认线 NNAL 未 pin；完整证据与 unresolved 项见[兼容矩阵](../../reference/compatibility-matrix.md)。

## 输出

一次成功执行输出 hidden states/logits、采样结果和更新后的缓存状态；底层还留下 stream timeline、kernel/operator 事件、allocator 变化及 collective 事件。只有第一组是服务功能结果，后一组是性能证据。后端不可用时，探针输出 `available=false` 和 `validation_state="Hardware Required"`，绝不会生成虚构设备。

## 图解

### CUDA 与 CANN 执行栈

```mermaid
flowchart TB
    Core["共享 vLLM Core<br/>默认 upstream Scheduler / KV block identity"]
    Core --> GW["NVIDIA: GPUWorker + GPUModelRunner"]
    Core --> NP["Ascend: NPUPlatform"]
    NP --> NW["NPUWorker + NPUModelRunner"]
    NP -.->|配置条件| SO["RecomputeSchedulerConfig<br/>SchedulerDynamicBatch"]
    SO -.->|覆盖 config/class| Core
    GW --> PT["PyTorch CUDA dispatcher"]
    NW --> NPT["PyTorch + torch_npu / PrivateUse1"]
    PT --> CG["torch.compile / CUDA Graph"]
    NPT --> AG["AscendCompiler / fusion / ACLGraph"]
    CG --> CU["CUDA kernels + CUDA Runtime streams"]
    AG --> CA["Ascend operators + CANN aclrt streams"]
    CU --> NC["NCCL + CUDA allocator + NVIDIA GPU"]
    CA --> HC["HCCL + NPU allocator + Atlas NPU"]
```

### collective 的共同语义与不同实现

```mermaid
flowchart LR
    T["同一 collective 契约<br/>rank、dtype、count、顺序一致"]
    T --> N1["NVIDIA rank process"] --> N2["NCCL call on CUDA stream"] --> N3["NVLink / PCIe / IB"]
    T --> A1["Ascend rank process"] --> A2["HCCL call / task on NPU stream"] --> A3["Atlas interconnect / network"]
    N3 --> O["数学结果可对照<br/>性能与调试接口不可直接类比"]
    A3 --> O
```

## 源码入口

- vLLM `v0.18.0` 的 [`GPUModelRunner`](https://github.com/vllm-project/vllm/blob/bcf2be96120005e9aea171927f85055a6a5c0cf6/vllm/v1/worker/gpu_model_runner.py) 是 NVIDIA 主路径入口。
- vLLM-Ascend `v0.18.0` 的 [`NPUPlatform`](https://github.com/vllm-project/vllm-ascend/blob/v0.18.0/vllm_ascend/platform.py) 注册 worker、attention、communicator、compiler 与 graph wrapper。
- CANN Runtime 的 [`aclrt` API 分类](https://www.hiascend.com/document/detail/en/CANNCommunityEdition/900/API/runtimeapi/aclcppdevg_03_1952.html)覆盖 device、stream、memory 和 kernel launch。
- 每个可核验断言均登记在[来源登记表](../../reference/source-registry.md)。

## 实验

在无加速器环境也可执行：

```bash
python -m labs.backend_probe.probe --json
```

先检查 `available` 和 `validation_state`，再看版本与设备名。若要比较两条栈，必须在各自兼容矩阵行内启动相同模型和请求，分别保存框架 trace；不要把探针当性能基准。工具选择见[后端观测工具地图](../../reference/tool-map.md)。本章硬件状态为 **Hardware Required**。

## 常见误区

1. **“上层都是 PyTorch，所以底层等价。”** 分派键、算子实现、图捕获和内存分配器均不同。
2. **“vLLM 版本相同就能共用 torch 版本。”** CUDA 与 Ascend 的官方 `v0.18.0` 依赖行明确不同。
3. **“collective 名字相同，拓扑与性能就相同。”** 数学语义可对照，传输实现和观测方式不可外推。
4. **“没有设备也应给出默认型号。”** 正确结果是 `Hardware Required`，而不是猜测。

## 参考资料

- [vLLM v0.18.0 GPU 安装](https://docs.vllm.ai/en/v0.18.0/getting_started/installation/gpu/)
- [vLLM-Ascend v0.18.0 安装](https://docs.vllm.ai/projects/ascend/en/v0.18.0/installation.html)
- [vLLM-Ascend v0.18.0 Release Notes](https://docs.vllm.ai/projects/ascend/en/v0.18.0/user_guide/release_notes.html)
- [CUDA C Programming Guide 12.9.1](https://docs.nvidia.com/cuda/archive/12.9.1/cuda-c-programming-guide/index.html)
- [CANN 9.0.0 Release Notes](https://www.hiascend.com/document/detail/en/CANNCommunityEdition/900/releasenote/release-notes.md)
