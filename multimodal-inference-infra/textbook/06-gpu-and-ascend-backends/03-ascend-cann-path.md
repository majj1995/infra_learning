# Ascend CANN 执行路径

## 学习目标

- 追踪 `NPUModelRunner` 经 `torch_npu`、CANN Runtime 到 Ascend 算子执行的路径。
- 解释 ACLGraph、NPU stream、KV cache 和 HCCL 的职责边界。
- 正确描述 vLLM-Ascend `v0.18.0` 对 Atlas A2/A3 的证据，不把一个 SoC 名称外推到整代硬件。

## 为什么存在

Ascend 不是给 CUDA API 改名。vLLM-Ascend 用 platform plugin 接上相同的 vLLM Core，再替换 worker、runner、attention、compiler、graph wrapper 和 communicator。下层由 `torch_npu` 把 NPU 设备接入 PyTorch，CANN 提供算子、runtime、编译和通信能力。因此，迁移排障必须先判断问题在共享 Core，还是已进入 Ascend 专属层。

## 调用入口

vLLM-Ascend 的 `register()` 返回 `vllm_ascend.platform.NPUPlatform`。`NPUPlatform` 在 worker class 为 `auto` 时选择 `NPUWorker`，并注册 NPU attention backend、`AscendCompiler`、`ACLGraphWrapper` 和 `NPUCommunicator`。`NPUWorker.execute_model()` 调 `NPUModelRunner`；后者继承上游 `GPUModelRunner` 以复用 runner 契约，但在 NPU 包装上下文中适配执行，不能因此称为 CUDA 运行时。

版本化 `v0.18.0` 安装页给出的可复现部署行是 vLLM/vLLM-Ascend `0.18.0`、PyTorch `2.9.0`、`torch-npu 2.9.0.post2`、CANN/NNAL `9.0.0`。另一个 latest 版本策略表仍列 CANN `8.5.1` 和不同的 `torch-npu` 构建；本教材把它登记为来源冲突，不把两行拼装。详见[兼容矩阵](../../reference/compatibility-matrix.md)。

## 关键对象

| 对象 | 角色 | 版本特定事实 |
| --- | --- | --- |
| `NPUPlatform` | 后端注册与 capability hook | `device_type="npu"`、PrivateUse1、选择 NPU worker/attention/compiler/communicator |
| `NPUWorker` | 初始化设备、profile 非 KV 占用、装载与执行 | `determine_available_memory()` 用请求预算减去 profile 的非 KV 占用 |
| `NPUModelRunner` | 复用 runner 数据契约并实现 NPU 执行 | 继承 `GPUModelRunner` 不表示运行 CUDA kernel |
| `torch_npu` | PyTorch NPU device 与算子分派桥 | 版本必须与 PyTorch/CANN 行匹配 |
| `AscendCompiler` / fusion pass | Ascend 图编译与图融合 hook | `NPUPlatform` 的 simple compile backend 为 eager，另由专属 compiler hook 接管 |
| `ACLGraphWrapper` | 按 descriptor capture/replay NPU graph | 约束不匹配时调用原 runnable |
| `NPUCommunicator` / HCCL | rank 间 collective | 数学语义可与 NCCL 对照，API、拓扑和调试方式不同 |

硬件标签也必须按来源写：安装页对 A2 CPU-only build 明示 `SOC_VERSION=ascend910b1`，对 A3 明示 `SOC_VERSION=ascend910_9391`，并分别提供 `v0.18.0` 与 `v0.18.0-a3` 镜像。本教材把前者作为“910B/A2”证据；对用户常说的“910C”，只记录版本页可证明的 A3/`ascend910_9391`，不宣称它覆盖所有 910C 变体。

## 执行时序

1. `NPUWorker` 接收共享的 `SchedulerOutput`，runner 更新 input batch、block table 和 attention metadata。
2. runner/compile wrapper 选择 eager、编译图或匹配的 ACLGraph replay。
3. PyTorch dispatcher 通过 `torch_npu`/PrivateUse1 进入 Ascend 算子或自定义算子。
4. CANN Runtime 设置 device/stream，并把算子或已加载 kernel 任务提交到 stream；AI Core/Vector Core 执行。
5. 并行层按 rank 顺序调用 HCCL；结果回到 runner/sampler，再交还共享 Core。

```mermaid
sequenceDiagram
    participant C as EngineCore / Executor
    participant R as NPUWorker / NPUModelRunner
    participant T as torch_npu / Ascend ops
    participant A as CANN aclrt / NPU stream
    participant N as Atlas NPU
    C->>R: execute_model(SchedulerOutput)
    R->>R: update buffers + slot mapping
    alt ACLGraph descriptor hit
        R->>T: graph replay
    else compile/eager fallback
        R->>T: model forward / Ascend custom ops
    end
    T->>A: enqueue operator/kernel tasks
    A-->>T: asynchronous submission result
    A->>N: execute in stream dependency order
    N-->>R: hidden states / output tensors
    R-->>C: sampled tokens and runner output
```

## 状态变化

- `NPUWorker` 的 memory profile 先估算模型、activation 和运行时等非 KV 占用，再从请求预算中得出可用于 KV cache 的空间；这不是 Core 的 block 数量决策本身。
- 权重、KV tensors、persistent input buffers 和 ACLGraph 需要的稳定缓冲区驻留在 NPU 内存；Core 只持逻辑 block metadata。
- `ACLGraphWrapper` 以 `BatchDescriptor` 查缓存：runtime mode 不支持或 descriptor 不匹配就调用原 runnable；匹配则在捕获后的稳定 buffer 上 replay。
- HCCL 的 rank/count/dtype/order 必须一致。CANN 9.0 的 HCCL API 覆盖 AllReduce、AllGather、ReduceScatter、AlltoAll 等，但这不证明某个模型路径已在特定 A2/A3 拓扑上达到性能目标。

## 输出与观测

| 问题 | Ascend 证据 | 边界 |
| --- | --- | --- |
| PyTorch operator、kernel、memory、communication timeline | Ascend PyTorch Profiler / MindStudio Insight | 需设备与匹配软件栈 |
| 服务级调度与 NPU 执行关联 | MS Service Profiler | 与请求 trace ID/时间窗对齐 |
| 设备健康与粗粒度资源状态 | `npu-smi` | 不能代替 operator trace |
| HCCL hang/慢通信 | HCCL 日志、rank 顺序与独立 collective 验证 | 先限定日志范围，避免泄露或海量输出 |

完整地图见[后端观测工具地图](../../reference/tool-map.md)。[后端探针](../../labs/backend_probe/probe.py)只在运行时延迟发现 `torch_npu`，不会因普通 CPU 环境缺包而使导入崩溃。

## 图解

### ACLGraph 捕获与回退

```mermaid
flowchart TD
    E["NPUModelRunner execution"] --> D["BatchDescriptor + runtime mode"]
    D --> M{"graph mode supported and descriptor cached?"}
    M -- no, first eligible call --> C["AscendCompiler / graph fusion<br/>ACLGraph capture"]
    M -- no, ineligible --> R["original runnable / eager operators"]
    M -- yes --> P["ACLGraph replay<br/>reuse persistent buffers"]
    C --> S["CANN stream tasks"]
    R --> S
    P --> S
```

### KV cache 与 NPU 内存

```mermaid
flowchart LR
    CM["Core KV block metadata"] --> SO["SchedulerOutput block IDs"]
    SO --> MR["NPUModelRunner<br/>block table / slot mapping"]
    PR["NPUWorker memory profile"] --> B["KV memory budget"]
    B --> KV["NPU-resident KV tensors"]
    MR --> KV
    W["NPU-resident weights"] --> OP["Ascend attention/model operators"]
    KV --> OP
    OP --> KV
    OP --> H["hidden states / logits"]
```

## 源码入口

- [`NPUPlatform`](https://github.com/vllm-project/vllm-ascend/blob/v0.18.0/vllm_ascend/platform.py)
- [`NPUWorker`](https://github.com/vllm-project/vllm-ascend/blob/v0.18.0/vllm_ascend/worker/worker.py) 与 [`NPUModelRunner`](https://github.com/vllm-project/vllm-ascend/blob/v0.18.0/vllm_ascend/worker/model_runner_v1.py)
- [`ACLGraphWrapper`](https://github.com/vllm-project/vllm-ascend/blob/v0.18.0/vllm_ascend/compilation/acl_graph.py)
- [CANN Runtime kernel launch 流程](https://www.hiascend.com/document/detail/en/CANNCommunityEdition/900/API/runtimeapi/aclcppdevg_03_1830.html)
- 所有断言与版本冲突见[来源登记表](../../reference/source-registry.md)。

## 实验

```bash
python -m labs.backend_probe.probe --json
```

在无 NPU 环境，预期 `ascend.available=false` 且为 `Hardware Required`。在目标设备上，先核对 `torch`、`torch_npu`、`vllm` 与 `vllm-ascend` 版本，再用小模型分别跑 eager/ACLGraph，保存 profiler timeline，并验证：设备名、SoC/image 行、capture/replay 或回退、KV 分配阶段、HCCL collective 顺序。本实验为 **Hardware Required**。

## 常见误区

1. `NPUModelRunner` 继承 `GPUModelRunner` 就是在 NPU 上模拟 CUDA；它复用的是上层 runner 契约。
2. ACLGraph 是任何 shape 都能 replay 的动态图；descriptor、buffer 和算子能力有明确约束。
3. A3 的一个 `SOC_VERSION` 足以证明所有“910C”型号；官方版本页没有给出这个泛化结论。
4. 把 latest 版本策略表和 `v0.18.0` 安装页各取一半；这会制造未经官方发布的混合栈。
5. `npu-smi` 能定位 operator 慢点；它是健康/资源概览，不是算子时间线。

## 参考资料

- [vLLM-Ascend v0.18.0 Installation](https://docs.vllm.ai/projects/ascend/en/v0.18.0/installation.html)
- [vLLM-Ascend ACL Graph design](https://docs.vllm.ai/projects/ascend/en/v0.18.0/developer_guide/Design_Documents/ACL_Graph.html)
- [vLLM-Ascend Service Profiling Guide](https://docs.vllm.ai/projects/ascend/en/v0.18.0/developer_guide/performance_and_debug/service_profiling_guide.html)
- [CANN 9.0.0 Runtime APIs](https://www.hiascend.com/document/detail/en/CANNCommunityEdition/900/API/runtimeapi/aclcppdevg_03_1952.html)
- [HCCL 高阶 API](https://www.hiascend.com/document/detail/en/CANNCommunityEdition/900/API/ascendcopapi/atlasascendc_api_07_0869.html)
