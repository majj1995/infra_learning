# NVIDIA CUDA 执行路径

## 学习目标

- 追踪 `GPUModelRunner.execute_model()` 到 CUDA kernel 入队的边界。
- 解释 CUDA stream、graph replay、KV cache 驻留与 NCCL collective 如何交叉。
- 为每类性能问题选择正确工具，而不是只看一个“GPU 利用率”。

## 为什么存在

Python 返回慢不代表 kernel 慢：可能是 CPU 准备、首次编译、同步、显存分配、collective 或 kernel 本身。CUDA 调用通常异步入 stream，因而主机调用耗时与设备执行耗时是两条时间线。只有把 vLLM 对象、PyTorch 图边界和 CUDA 事件对齐，才能定位瓶颈。

## 调用入口

固定口径是 vLLM `v0.18.0` 的 V1 旧 runner（`VLLM_USE_V2_MODEL_RUNNER=False`）：`EngineCore.step()` 产生 `SchedulerOutput`，executor 调 `GPUWorker.execute_model()`，再进入 `GPUModelRunner.execute_model()`。模型 forward 通过 PyTorch/CUDA 算子落到 runtime；TP/PP 需要时由 communicator 发起 NCCL 操作。

本章软件分析行是 vLLM `0.18.0`、PyTorch `2.10.0`、CUDA Toolkit `12.9.1`。NCCL `2.27.7` 和 Nsight Systems `2025.3` 是与 CUDA 12.9 有官方兼容证据的观测/通信基线，并不声称每个 PyTorch wheel 必然内嵌这两个精确版本；实际值须由目标环境验证。

## 关键对象

| 对象 | 职责 | 不应归给它的职责 |
| --- | --- | --- |
| `GPUWorker` | 初始化 CUDA device、测可用 KV 内存、装载/执行模型 | Core 调度决策 |
| `GPUModelRunner` | 整理 input batch/block table、选择执行模式、forward 与 sample | CUDA driver 调度 kernel 的细节 |
| `torch.compile` / vLLM compile wrapper | 捕获与编译可支持的图段 | 保证任意 shape/attention backend 都可捕获 |
| CUDA Graph | 重放已捕获的设备工作和地址关系 | 替代所有动态图/CPU 调度 |
| CUDA stream | 保持设备工作队列与依赖 | 自动保证不同 stream 无数据竞争 |
| CUDA allocator | 管理权重、workspace、activation、KV tensor 的设备存储 | 管理 Core 里的逻辑 block metadata |
| NCCL communicator | 执行 rank 间 collective | 自动修复各 rank 调用顺序不一致 |

## 执行时序

1. runner 把 scheduled tokens、positions、slot mapping 与 attention metadata 写入复用缓冲区。
2. 根据 `BatchDescriptor` 和后端能力选择 eager、piecewise compile 或完整 graph replay。
3. PyTorch dispatcher 调用 ATen/CUDA 或 vLLM custom op；CUDA Runtime 把 kernel/memcpy 送入 stream。
4. stream 按依赖在 GPU 上执行；TP/PP 路径在约定顺序发起 NCCL collective。
5. hidden states 返回到 lm-head/sampler 路径；Core 后续更新请求和 block metadata。

```mermaid
sequenceDiagram
    participant C as EngineCore / Executor
    participant R as GPUWorker / GPUModelRunner
    participant P as PyTorch + vLLM ops
    participant U as CUDA Runtime / stream
    participant G as NVIDIA GPU
    C->>R: execute_model(SchedulerOutput)
    R->>R: update InputBatch + slot mapping
    alt captured descriptor
        R->>P: replay compiled/CUDA graph
    else eager or fallback
        R->>P: model forward / custom ops
    end
    P->>U: enqueue kernels and copies
    U-->>P: asynchronous return
    U->>G: execute in stream dependency order
    G-->>R: hidden states / logits-visible result
    R-->>C: sampled tokens and runner output
```

## 状态变化

- **内存**：权重通常长期驻留；runner 的 persistent input buffers 被复用；KV cache 在 profile 后按可用预算创建，block table/slot mapping 负责把逻辑 token 位置映射到设备 KV tensor。临时 activation/workspace 在每步变化。
- **图**：首次可出现 Dynamo/Inductor 编译和 CUDA Graph capture；随后只有 descriptor、地址和后端约束匹配才 replay，否则回退。
- **stream**：主机“已经返回”只代表工作已提交；事件、跨 stream wait 或显式同步才建立可观测完成点。
- **通信**：所有 rank 必须以兼容的 count、dtype、collective 类型和顺序参与，否则可能挂起或产生错误。

## 输出与观测

| 问题 | 首选证据 | 说明 |
| --- | --- | --- |
| CPU 空洞、launch 延迟、stream/collective 重叠 | Nsight Systems + NVTX/PyTorch trace | 看端到端 timeline |
| 单个 kernel 的 SM、memory、tensor pipe 指标 | Nsight Compute | 只 profile 有代表性的 kernel |
| PyTorch operator 与 shape/call stack | `torch.profiler` | 与 CUDA activity 关联 |
| 设备/驱动粗粒度健康 | `nvidia-smi` | 不能证明哪个算子慢 |
| NCCL 次序/拓扑问题 | NCCL 日志与独立 collective 测试 | 日志可能很大，先限定 rank/时间窗 |

完整、成对的工具地图见[后端观测工具地图](../../reference/tool-map.md)。[后端探针](../../labs/backend_probe/probe.py)只报告可用性、框架版本和设备名；它不做同步 benchmark。

## 图解

### KV cache 的逻辑与物理边界

```mermaid
flowchart LR
    S["Core KVCacheManager<br/>block_id / hash / refcount"] --> O["SchedulerOutput<br/>allocated blocks"]
    O --> B["GPUModelRunner<br/>BlockTable + slot_mapping"]
    B --> K["CUDA device KV tensors<br/>K/V pages in HBM"]
    W["weights: long-lived HBM"] --> F["forward kernels"]
    K --> F
    A["temporary activations/workspace"] --> F
    F --> K
    F --> X["hidden states / logits"]
```

### 编译与 graph 边界

```mermaid
flowchart TD
    E["execute_model + BatchDescriptor"] --> Q{"capture/compile constraints match?"}
    Q -- no --> DY["eager/dynamic PyTorch ops"]
    Q -- yes, first shape --> CP["torch.compile graph segments<br/>attention may remain custom-op boundary"]
    CP --> CAP["CUDA Graph capture<br/>fixed address/work queue assumptions"]
    Q -- yes, cached --> RP["CUDA Graph replay"]
    DY --> ST["CUDA stream"]
    CAP --> ST
    RP --> ST
```

## 源码入口

- [`GPUWorker`](https://github.com/vllm-project/vllm/blob/bcf2be96120005e9aea171927f85055a6a5c0cf6/vllm/v1/worker/gpu_worker.py)
- [`GPUModelRunner`](https://github.com/vllm-project/vllm/blob/bcf2be96120005e9aea171927f85055a6a5c0cf6/vllm/v1/worker/gpu_model_runner.py)
- [vLLM `torch.compile` integration](https://docs.vllm.ai/en/v0.18.0/design/torch_compile/) 与 [CUDA Graphs](https://docs.vllm.ai/en/v0.18.0/design/cuda_graphs/)
- [CUDA 12.9.1 Programming Guide](https://docs.nvidia.com/cuda/archive/12.9.1/cuda-c-programming-guide/index.html)
- 本章证据见[来源登记表](../../reference/source-registry.md)。

## 实验

先在任意环境执行安全探针：

```bash
python -m labs.backend_probe.probe --json
```

有 NVIDIA GPU 时，再固定模型、输入、并发、warm-up 和版本矩阵，分别保存一次 eager 与 graph-enabled 的 Nsight Systems trace。验证：设备名与运行框架版本；capture/replay 是否真的出现；KV tensor 分配是否在预期阶段完成；collective 是否与 compute 重叠。不要把首次编译步混入稳态延迟。本实验状态为 **Hardware Required**。

## 常见误区

1. CUDA API 返回即 kernel 完成；实际上多为异步提交。
2. CUDA Graph 总比 eager 快；不匹配会回退，capture 也有成本和静态约束。
3. Core block metadata 就是设备 KV tensor；二者通过 block table/slot mapping 连接但驻留位置不同。
4. `nvidia-smi` 的 busy 百分比能定位 kernel；它只提供粗粒度设备视角。
5. 兼容的 NCCL 版本等于实际 wheel 所带版本；必须在部署环境核验。

## 参考资料

- [vLLM v0.18.0 CUDA 安装](https://docs.vllm.ai/en/v0.18.0/getting_started/installation/gpu/)
- [vLLM v0.18.0 `requirements/cuda.txt`](https://raw.githubusercontent.com/vllm-project/vllm/v0.18.0/requirements/cuda.txt)
- [CUDA Toolkit 12.9.1 Release Notes](https://docs.nvidia.com/cuda/archive/12.9.1/cuda-toolkit-release-notes/index.html)
- [NCCL Overview](https://docs.nvidia.com/deeplearning/nccl/archives/nccl_2283/user-guide/docs/overview.html)
- [Nsight Systems 2025.3 User Guide](https://docs.nvidia.com/nsight-systems/2025.3/UserGuide/index.html)
