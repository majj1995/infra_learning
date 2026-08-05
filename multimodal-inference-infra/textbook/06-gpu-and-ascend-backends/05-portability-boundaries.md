# 可移植性边界与迁移决策

## 学习目标

- 用“共享契约、后端 capability、部署证据”三关判断功能是否可移植。
- 把版本、模型、算子、图、通信、内存与观测逐项验证。
- 在缺少硬件证据时给出 `Hardware Required`，而不是性能承诺。

## 为什么存在

同一 Python API 能成功 import，只证明最上层名称存在；同一模型能启动，也不证明量化 kernel、动态图 shape、collective 拓扑或性能目标成立。迁移最危险的做法是把“理论上语义相似”压成一个绿色勾。

本章把判断拆成四种结果：**Portable** 只指共享接口/逻辑；**Backend adaptation** 表示需要设备实现；**Version/model gated** 表示必须匹配官方矩阵；**Hardware Required** 表示没有目标设备 trace 就不能下结论。

## 输入

每次迁移评审需要以下可复现输入：

1. vLLM、plugin、PyTorch、设备扩展、runtime/toolkit、communication library 的精确版本；
2. 模型 revision、dtype、量化、attention backend、最大长度和多模态特性；
3. 目标硬件的精确产品/SoC、卡数、拓扑与容器 image；
4. 固定的 tokenized requests、sampling seed/确定性设置、并发与 KV 配置；
5. 功能容差、SLO、内存上限和必须保留的 profiler 证据。

[兼容矩阵](../../reference/compatibility-matrix.md)分别给出 NVIDIA 行、Ascend 默认线和 CANN 9.0 升级线；[后端探针](../../labs/backend_probe/probe.py)只提供其中一小部分运行环境事实，不能替代依赖行、scheduler 配置或模型/算子支持检查。

## 计算过程

### 逐层判定

| 检查层 | 可直接复用 | 必须后端验证 | 失败时动作 |
| --- | --- | --- | --- |
| Core / scheduler | EngineCore、request 状态和逻辑 KV block 契约；默认 Ascend 路径复用 upstream scheduler | 是否启用 recompute `RecomputeSchedulerConfig` 或 dynamic-batch `SchedulerDynamicBatch` overlay，以及它们是否仍遵守 worker/output 契约 | 先记录 scheduler 配置，再最小化到 scheduler/runner 边界 |
| 版本 | 同一个 vLLM release 名 | CUDA 与 Ascend 各自 torch/runtime 行 | 不混装；回到一条官方发布行 |
| 模型 | tokenizer/config 与业务语义 | model class、dtype、量化、multimodal、attention 支持 | 查版本化 support matrix，缩小特性 |
| 算子/编译 | 数学目标 | kernel 覆盖、精度、dynamic shape、fallback | 保存 operator/compile trace |
| graph | capture/replay 意图 | descriptor、稳定 buffer、同步/side effect | 比较 eager 基线，记录回退 |
| 内存/KV | block identity 与复用规则 | 物理 layout、allocator、workspace、容量 | 对照 profile 与峰值驻留 |
| 通信 | collective 数学语义 | rank order、dtype/count、拓扑、HCCL/NCCL | 单卡→独立 collective→多卡模型 |
| 观测 | 请求 ID、阶段和指标定义 | 工具格式、event 名与时间轴 | 使用各自工具，不强行一一改名 |

### 验证顺序

先做 import-safe probe 和版本核对，记录 upstream/recompute/dynamic-batch scheduler 选择；再单设备 eager；然后开启 compile/graph；随后独立验证 collective；最后才组合多卡、并发和多模态。每一步保留上一步作为对照。这样出现差异时，新增变量只有一类。

数值对照应选任务相关容差：不要只看最终 token，也比较 selected logits/hidden-state 摘要（在数据政策允许时）、finish reason、processed token 数和 KV reuse。性能对照则先 warm-up，分开 TTFT/ITL/吞吐/峰值内存，并保存设备 timeline。

## 输出

迁移结论应是一张带证据的判定表，而不是“已适配”：

| 维度 | 状态示例 | 最低证据 |
| --- | --- | --- |
| 环境 | Syntax/Logic Checked | probe JSON + 官方兼容行 |
| 功能 | Hardware Required / Passed | 固定输入输出与容差报告 |
| graph | Hardware Required / fallback / replay | profiler 中的 capture/replay 与 fallback 原因 |
| 内存 | Hardware Required | KV 预算、峰值和 OOM 边界 |
| 通信 | Hardware Required | rank 配置、独立 collective 与模型 trace |
| 性能 | Hardware Required | warm-up 后的请求指标 + 设备 timeline |

## 图解

### 可移植性决策树

```mermaid
flowchart TD
    START["固定模型、请求与目标硬件"] --> V{"软件是否来自一条官方兼容行?"}
    V -- no --> VX["停止：修复版本组合"]
    V -- yes --> SP{"Ascend scheduler path?"}
    SP -- default --> SU["upstream scheduler"]
    SP -- recompute --> SR["RecomputeSchedulerConfig"]
    SP -- dynamic-batch SLO --> SD["SchedulerDynamicBatch"]
    SU --> M{"模型 / dtype / quant / multimodal<br/>在版本化矩阵中支持?"}
    SR --> M
    SD --> M
    M -- no/unknown --> MX["缩小特性或 Hardware Required"]
    M -- yes --> E["单设备 eager 功能与数值对照"]
    E --> EP{"通过容差?"}
    EP -- no --> OP["定位 operator / precision / layout"]
    EP -- yes --> G["启用 compile / graph，检查 replay 或回退"]
    G --> C{"需要多 rank?"}
    C -- no --> P["warm-up 后测 SLO、内存并保存 trace"]
    C -- yes --> CC["独立 collective 验证<br/>再组合模型执行"]
    CC --> P
    P --> H{"有目标硬件证据?"}
    H -- no --> HR["结论：Hardware Required"]
    H -- yes --> R["分别报告功能、数值、特性、性能状态"]
```

### 迁移时保持与替换的边界

```mermaid
flowchart LR
    I["固定不变量<br/>request/tokens/model revision/SLO"] --> CORE["共享 Core 契约"]
    CORE --> N["NVIDIA adapter<br/>CUDA graph / kernels / NCCL / allocator"]
    CORE --> A["Ascend adapter<br/>ACLGraph / operators / HCCL / allocator"]
    N --> NE["Nsight / torch.profiler evidence"]
    A --> AE["Ascend Profiler / service profiler evidence"]
    NE --> CMP["统一指标定义下比较<br/>不统一底层事件名称"]
    AE --> CMP
```

## 源码入口

- [vLLM Platform Interface](https://docs.vllm.ai/en/v0.18.0/api/vllm/platforms/interface/)定义共享接缝。
- [vLLM quantization support](https://docs.vllm.ai/en/v0.18.0/features/quantization/)显示量化支持依赖硬件和实现。
- [vLLM-Ascend supported models](https://docs.vllm.ai/projects/ascend/en/v0.18.0/user_guide/support_matrix/supported_models.html)用于版本化 feature gate。
- [`NPUPlatform`](https://github.com/vllm-project/vllm-ascend/blob/v0.18.0/vllm_ascend/platform.py)展示实际替换点。
- 来源、访问日期和适用章节见[来源登记表](../../reference/source-registry.md)。

## 实验

建立两张环境卡片（CUDA/Ascend），保存：探针 JSON、容器/image 标识、版本矩阵行、模型 revision 和目标设备标签。然后用同一 tokenized workload 依次执行：单卡 eager、单卡 graph、collective micro-test、多卡模型、稳态 benchmark。每一步填写上面的六维状态表；未运行的格子必须写 **Hardware Required**。

探针命令：

```bash
python -m labs.backend_probe.probe --json
```

工具选择见[后端观测工具地图](../../reference/tool-map.md)。本教材当前没有目标 NVIDIA/Ascend 硬件 trace，因此不发布两栈性能排名。

## 常见误区

1. API/类名存在就等于特性支持；还需要版本化模型矩阵和设备运行证据。
2. 为了“同版本”强行让 CUDA/Ascend 使用同一 PyTorch；官方依赖行可以不同。
3. eager 通过就默认 graph 通过；capture 有额外的 shape、地址、算子和 side-effect 约束。
4. 单卡结果能证明多卡；collective 的顺序、拓扑和通信库是新增变量。
5. 最终 token 一样就可宣布性能等价；性能必须在统一 workload/指标定义下分别取 trace。
6. 把用户提供的“910C”直接映射为 Atlas A3/`ascend910_9391`；该映射在官方 `v0.18.0` 页面中是 **unknown**，必须先取得 exact product/SOC。

## 参考资料

- [vLLM v0.18.0 GPU Installation](https://docs.vllm.ai/en/v0.18.0/getting_started/installation/gpu/)
- [vLLM-Ascend v0.18.0 Installation](https://docs.vllm.ai/projects/ascend/en/v0.18.0/installation.html)
- [NVIDIA NCCL Collective Semantics](https://docs.nvidia.com/deeplearning/nccl/archives/nccl_2275/user-guide/docs/usage/collectives.html)
- [CANN 9.0.0 HCCL API](https://www.hiascend.com/document/detail/en/CANNCommunityEdition/900/API/ascendcopapi/atlasascendc_api_07_0869.html)
