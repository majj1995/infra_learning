# vLLM-Ascend 的适配边界

## 学习目标

- 指出 vLLM-Ascend 保留哪些上游 V1 对象、替换哪些平台对象。
- 从 plugin 注册追踪到 worker、runner、attention、compiler、graph 和 communicator。
- 区分接口复用、功能支持与后端专属优化三个不同层次。

## 为什么存在

把整个 vLLM fork 成两套会让 scheduler、KV 管理和服务协议迅速分叉；只替换一两个 CUDA 调用又覆盖不了 attention、graph、通信和内存差异。vLLM 的 platform interface 提供中间边界：共享 Core 定义执行契约，vLLM-Ascend 插件在设备接缝处注册一组 NPU 实现。默认 scheduler 仍来自 upstream，但插件也提供两个条件式 overlay：recompute 配置替换 scheduler config，dynamic-batch SLO 配置替换 scheduler class。

这条边界也决定排障归属。若请求从 `WAITING` 到 `RUNNING` 的状态错误，先确认是否启用了 Ascend scheduler overlay：默认路径查 upstream scheduler，recompute/dynamic-batch SLO 路径同时查插件配置/实现；若同一 `SchedulerOutput` 在 NPU 上出现算子、graph 或 HCCL 问题，才进入 worker/runner 和 CANN 层。

## 调用入口

包入口 `vllm_ascend.register()` 返回 `vllm_ascend.platform.NPUPlatform`。vLLM 加载 platform 后，通过其 hook 选择：

- `NPUWorker`（常规 A2/A3 路径，另有 310P/Xlite 分支）；
- `AscendAttentionBackend`、`AscendMLABackend` 或 `AscendSFABackend`；
- `AscendCompiler` 与 `GraphFusionPassManager`；
- `ACLGraphWrapper`；
- `NPUCommunicator`。

此外，`check_and_update_config()` 仅在条件命中时改变 scheduler：`recompute_scheduler_enable` 通过 `RecomputeSchedulerConfig.initialize_from_config()` 覆盖 `vllm_config.scheduler_config`；`SLO_limits_for_dynamic_batch != -1` 时把 `scheduler_cls` 设为 `vllm_ascend.core.scheduler_dynamic_batch.SchedulerDynamicBatch`。条件均未命中时才是纯 upstream scheduler。

`NPUModelRunner(GPUModelRunner)` 是值得特别说明的复用：父类提供 V1 batch、block table、sampling 等结构，但子类与包装上下文把 device、operator、graph 和通信落到 NPU。类继承关系不是硬件执行关系。

## 关键对象

| vLLM 共享/默认对象 | vLLM-Ascend 接点 | 适配后行为 |
| --- | --- | --- |
| `EngineCore` / scheduler 边界 | 默认复用 upstream；recompute → `RecomputeSchedulerConfig`；dynamic-batch SLO → `SchedulerDynamicBatch` | EngineCore/worker 契约仍共享；可选 scheduler config/class 属插件 overlay，行为需单独验证 |
| `KVCacheManager` / `BlockPool` | 不替换逻辑层 | block identity/refcount 保持；物理 tensor 由 NPU runner 分配 |
| platform interface | `NPUPlatform` | 报告 NPU capability，注册下面各 hook |
| `GPUWorker` | `NPUWorker` | NPU 初始化、memory profile、load/execute |
| `GPUModelRunner` 契约 | `NPUModelRunner` | 复用 runner 基类并适配 NPU buffers/operators |
| CUDA attention backend | Ascend attention/MLA/SFA backend | 选用 Ascend 支持的算子实现 |
| CUDA compile/graph | `AscendCompiler` + `ACLGraphWrapper` | fusion/compile 与 ACLGraph capture/replay |
| NCCL communicator | `NPUCommunicator` / HCCL | NPU rank collective |

## 执行时序

1. 启动时加载插件并实例化 `NPUPlatform`。
2. platform 根据配置填写 worker、attention、compiler、graph 和 communicator 类，并按 recompute/dynamic-batch SLO 条件保留 upstream scheduler 或覆盖 config/class。
3. 默认或条件式 scheduler 调度请求；executor 仍按统一 worker 接口分发 `SchedulerOutput`。
4. `NPUWorker` 交给 `NPUModelRunner`，runner 复用上游数据结构，调用 Ascend attention/custom ops。
5. compiler/ACLGraph 选择编译、捕获、重放或 eager 回退；并行路径经 HCCL。
6. runner output 回到当前选定的 scheduler/output processor；请求生命周期契约仍由 EngineCore 侧维护，但启用 overlay 时 scheduler 行为不能只归因于 upstream。

```mermaid
sequenceDiagram
    participant L as vLLM plugin loader
    participant P as NPUPlatform
    participant C as EngineCore + selected scheduler
    participant W as NPUWorker / NPUModelRunner
    participant B as Ascend compiler/ops/ACLGraph/HCCL
    L->>P: register() -> NPUPlatform
    P-->>L: device hooks + optional scheduler config/class overlay
    C->>W: execute_model(SchedulerOutput)
    W->>W: reuse V1 runner structures
    W->>B: NPU-specific forward/collective
    alt descriptor supports graph
        B->>B: capture or replay ACLGraph
    else unsupported/dynamic
        B->>B: eager operator fallback
    end
    B-->>W: tensors
    W-->>C: runner output / sampled tokens
```

## 状态变化

| 时点 | 共享状态 | Ascend 专属状态 |
| --- | --- | --- |
| platform 初始化 | engine/config 已建立 | NPU capability 已注册；scheduler 默认 upstream，或按条件覆盖 config/class |
| worker 初始化 | executor rank 已确定 | NPU device、HCCL communicator、runner 建立 |
| cache 初始化 | Core block metadata/预算 | NPU KV tensor 与 allocator 状态 |
| 首次 eligible batch | request/token 状态推进 | compile/capture cache 生成 |
| 稳态 step | scheduler 重排请求和 block | ACLGraph replay/eager、attention op、HCCL task |
| 完成/释放 | Core 回收逻辑 blocks | 对应 device slots 可被后续请求覆盖 |

“同一状态名”不表示“同一实现”。例如 Core 的 KV block 空闲只说明逻辑所有权变化，NPU HBM 是否立刻归还 allocator 取决于设备 tensor/allocator 生命周期。

## 输出与观测

功能对照至少覆盖：token 结果/容差、请求完成原因、KV reuse 行为、batch/shape 组合和并行 world size。实现对照则覆盖：选择了哪个 attention backend、是否 ACLGraph replay、compile fallback 原因、NPU 内存预算和 HCCL timeline。

[后端探针](../../labs/backend_probe/probe.py)适合做启动前事实检查，不会验证模型支持或性能。型号/模型/特性组合必须再查 `v0.18.0` supported-model matrix，并在目标硬件运行。工具问题到证据的映射见[工具地图](../../reference/tool-map.md)。

## 图解

### 组件替换图

```mermaid
flowchart TB
    API["API / InputProcessor"] --> CORE["共享 V1 EngineCore<br/>默认 upstream Scheduler + KVCacheManager"]
    CORE --> EX["共享 Executor contract"]
    EX --> CUDA["上游 CUDA platform"]
    EX --> PLUG["vllm_ascend.register() -> NPUPlatform"]
    PLUG -.->|recompute_scheduler_enable| RS["RecomputeSchedulerConfig"]
    PLUG -.->|dynamic-batch SLO != -1| DS["SchedulerDynamicBatch"]
    RS -.->|覆盖 scheduler config| CORE
    DS -.->|覆盖 scheduler class| CORE
    CUDA --> GW["GPUWorker / GPUModelRunner"]
    CUDA --> CB["CUDA attention / compile / graph / NCCL"]
    PLUG --> NW["NPUWorker / NPUModelRunner"]
    PLUG --> AB["Ascend attention / compiler / ACLGraph / HCCL"]
    GW --> OUT["共享 runner output contract"]
    NW --> OUT
    OUT --> CORE
```

### 适配层的责任检查

```mermaid
flowchart LR
    X{"问题首次出现在哪里?"}
    X -- request state/token budget --> S{"Ascend scheduler overlay enabled?"}
    S -- no --> C["upstream scheduler"]
    S -- recompute --> RC["RecomputeSchedulerConfig"]
    S -- dynamic-batch SLO --> DB["SchedulerDynamicBatch"]
    X -- worker init/memory profile --> W["NPUWorker"]
    X -- batch/slot/forward --> R["NPUModelRunner"]
    X -- attention/compile/graph --> O["Ascend backend + CANN"]
    X -- cross-rank --> H["NPUCommunicator + HCCL"]
    C --> V["用共同契约测试"]
    RC --> V
    DB --> V
    W --> P["目标 NPU trace"]
    R --> P
    O --> P
    H --> P
```

## 源码入口

- [`vllm_ascend.__init__.py`](https://github.com/vllm-project/vllm-ascend/blob/v0.18.0/vllm_ascend/__init__.py) 的 `register()`。
- [`platform.py`](https://github.com/vllm-project/vllm-ascend/blob/v0.18.0/vllm_ascend/platform.py) 的各项替换 hook。
- [`worker.py`](https://github.com/vllm-project/vllm-ascend/blob/v0.18.0/vllm_ascend/worker/worker.py) 与 [`model_runner_v1.py`](https://github.com/vllm-project/vllm-ascend/blob/v0.18.0/vllm_ascend/worker/model_runner_v1.py)。
- [`attention_v1.py`](https://github.com/vllm-project/vllm-ascend/blob/v0.18.0/vllm_ascend/attention/attention_v1.py) 与 [`acl_graph.py`](https://github.com/vllm-project/vllm-ascend/blob/v0.18.0/vllm_ascend/compilation/acl_graph.py)。
- 固定版本证据见[来源登记表](../../reference/source-registry.md)。

## 实验

先运行：

```bash
python -m labs.backend_probe.probe --json
```

再设计一个“相同 Core 输入、不同后端证据”的小实验：固定 vLLM 版本、模型 revision、tokenized input、采样确定性参数与 block size；在 CUDA 和 Ascend 的各自兼容行中执行；对照 Core 的 scheduled token 数和输出，再分别用 Nsight/Ascend Profiler 验证后端路径。结果表必须分成功能等价、数值容差、性能和特性覆盖四列。本实验为 **Hardware Required**。

## 常见误区

1. vLLM-Ascend 总是替换或从不替换 scheduler；默认路径复用 upstream，但 recompute 和 dynamic-batch SLO 配置会条件式覆盖 scheduler config/class。
2. 继承 `GPUModelRunner` 等于复用 CUDA kernel；复用的是 Python 契约和部分 runner 逻辑。
3. 能加载模型等于所有量化、attention、graph 和多模态特性都支持；必须查版本化矩阵并实测。
4. 输出 token 相同就证明性能移植完成；功能、数值、性能和可观测性是四种验证。
5. 插件优化可以反向定义 Core 语义；Core 的 request/block 真相仍在上游对象。

## 参考资料

- [vLLM-Ascend v0.18.0 Documentation](https://docs.vllm.ai/projects/ascend/en/v0.18.0/)
- [vLLM-Ascend Supported Models](https://docs.vllm.ai/projects/ascend/en/v0.18.0/user_guide/support_matrix/supported_models.html)
- [ACL Graph Design](https://docs.vllm.ai/projects/ascend/en/v0.18.0/developer_guide/Design_Documents/ACL_Graph.html)
- [vLLM Platform Interface](https://docs.vllm.ai/en/v0.18.0/api/vllm/platforms/interface/)
