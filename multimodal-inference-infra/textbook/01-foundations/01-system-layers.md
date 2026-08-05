# 系统分层：从模型语义到硬件执行

## 学习目标

- 用模型、推理引擎、设备后端、硬件四层描述一次多模态推理。
- 判断一个现象首先属于哪一层，并沿相邻层寻找证据。
- 区分“改变输出语义”和“改变执行方式”的配置。

## 为什么存在

“模型很慢”不是一个可操作的诊断。慢可能来自模型本身需要处理更多视觉 Token，也可能来自引擎排队、后端选择了不同算子，或硬件正在等待内存。若不先划清边界，模型正确性、调度策略和设备利用率会被错误地归为同一问题。

本书固定采用四层词汇。它是诊断边界，不声称每个软件项目都恰好使用四个进程或四个类；例如 vLLM 的 `LLMEngine` 同时覆盖输入处理、调度、模型执行和输出处理，而 worker 中的 model runner 才实际持有模型对象。

## 输入

分层分析至少记录以下输入：

1. 模型标识、修订版、权重精度和 model-forward 配置；
2. 与该 revision 配套的 processor、tokenizer、template，以及独立的生成/停止参数；
3. 引擎版本、批处理与调度配置、KV Cache 配置；
4. 后端名称、算子/编译/通信库版本与环境变量；
5. 设备型号、数量、拓扑、驱动和可用内存。

本书的业务输入始终来自[固定请求](../../labs/common/canonical_request.py)：同一张几何图、同一提示词、贪心解码、种子 `7`、`max_new_tokens=32`。固定请求让跨层比较只改变一个执行因素。

## 计算过程

四层定义如下。这里“单位”是配置记录的计量方式；不能换算的身份字段标为“无物理单位”。

| 层 | 本书中的定义 | 典型输入/输出 | 单位与观测边界 | 常见错归因 | 能直接影响什么 |
| --- | --- | --- | --- | --- | --- |
| 模型（model） | 以权重参数化的计算图；执行边界固定为输入张量/已有状态到 logits/新 KV | 输入张量、KV → logits、KV 状态 | 模型 ID、revision、dtype，无统一物理单位；边界是一轮 forward | 把 processor、sampling、排队或序列化归入 model forward | 层数、KV 头数、logits、张量形状与理论计算量 |
| 推理引擎（engine） | 接收请求并执行输入语义契约，完成调度、批处理、缓存管理、model-forward 编排、生成策略与输出处理 | 请求 → 模型输入/已调度批次 → 选中 Token/响应 | 请求数、Token、ms；边界从引擎入口到引擎输出 | 把并发等同执行批；把模型 revision 配套规则误当模型 forward | TTFT、TPOT、吞吐、并发、KV 分配、sampling/stopping |
| 设备后端（backend） | 把框架算子映射到特定设备运行时、内核、编译器与通信实现的适配层 | 张量算子 → 内核/图/通信调用 | 内核时间、字节、带宽；边界从算子派发到设备运行时 | 把后端名当成硬件型号；只凭模型名推断所用内核 | 算子选择、融合、图捕获、内存布局、通信路径 |
| 硬件（hardware） | 实际执行计算、存储和传输的 CPU、GPU/NPU、内存与互连 | 内核和 DMA/通信命令 → 完成事件 | ns/µs/ms、byte、FLOP/s、byte/s、W；边界是指定设备和采样窗口 | 用单个“利用率”代表所有资源饱和度 | 可用算力、容量、带宽、拓扑、功耗与热限制 |

层间是约束关系：模型 forward 规定张量“算什么”；与 revision 绑定的 processor/tokenizer/template 规定原始请求如何变成输入张量，但由引擎输入路径执行；生成策略规定如何从 logits 选择 Token 和停止。引擎决定“何时把哪些请求一起算”，后端决定“如何映射为设备操作”，硬件给出“以什么资源上限执行”。一次性能变化可能沿多层传播，因此结论必须同时注明变更层与测量层。

## 输出

分层分析的输出不是一句“GPU 瓶颈”，而是一条可复核的因果链，例如：

> 固定模型与请求；引擎提高并发后，运行请求数上升；后端时间线上 decode 内核间隙缩短；硬件 DRAM 吞吐接近峰值；输出吞吐增加但 TPOT 的 P99 变差。

这条结论把变更、机制、设备证据和用户指标分开。后续章节使用[术语表](../../reference/glossary.md)中的固定名称。

## 图解

```mermaid
flowchart TB
    X[Client / 调用方]
    A[模型层<br/>权重、计算图、logits / KV]
    B[推理引擎层<br/>请求、调度、批处理、KV Cache]
    C[设备后端层<br/>算子、编译、内核、通信]
    D[硬件层<br/>CPU、GPU/NPU、内存、互连]
    O[Observability<br/>事件、指标、trace]
    P[输入语义契约<br/>processor / tokenizer / template]
    G[Generation policy<br/>greedy / sampling / stopping]
    X -->|request| B
    P -.->|revision 配套规则| B
    B -->|已调度 batch / 模型调用| A
    A -->|张量算子 / 编译图| C
    C -->|内核、拷贝与通信命令| D
    D -->|完成事件与错误| C
    C -->|张量结果| A
    A -->|logits 与 KV 状态| B
    G -.->|Token 选择与停止规则| B
    B -->|Token / response| X
    B -.->|服务事件| O
    C -.->|算子与运行时事件| O
    D -.->|设备计数器| O
```

**图 1-1　多模态推理四层边界。** 从 Client 的 request 开始：引擎按左侧输入语义契约生成张量，组成已调度 batch 并调用模型；模型计算图经后端驱动硬件，结果按“硬件→后端→模型→引擎”返回为 logits/KV，再由引擎按右侧 generation policy 选择 Token/停止并响应 Client。最后读三条遥测虚线。processor 与 generation policy 和模型 revision/请求语义有关，但不在 model-forward 实线边界内。

## 源码入口

- 固定业务输入：[labs/common/canonical_request.py](../../labs/common/canonical_request.py)
- 四层官方对照：[来源登记表](../../reference/source-registry.md)
- 后续共用名称：[reference/glossary.md](../../reference/glossary.md)

## 实验

状态：`Syntax/Logic Checked`。本实验只检查固定请求，不需要模型权重或加速器。

```bash
cd multimodal-inference-infra
.venv/bin/python - <<'PY'
from pathlib import Path
from labs.common.canonical_request import load_canonical_request
r = load_canonical_request(Path.cwd())
print(r.image_path.name, r.seed, r.max_new_tokens)
PY
```

预期关键输出为 `canonical-vlm-scene.svg 7 32`。它只验证请求契约，不能证明任何后端或硬件性能。

## 常见误区

- **端到端行为只由模型文件决定。** model forward 的确只处理张量，但端到端语义还依赖与 revision 配套、由输入路径执行的 processor/template，以及独立 generation policy；这些不应反向吞进模型执行边界。
- **引擎等于 HTTP 服务。** API 前端只是边界的一部分；调度器、缓存管理和 worker 也属于引擎责任。
- **CUDA/CANN 等于设备。** 它们是软件栈的一部分；同一后端可能运行在不同型号、拓扑和频率状态的硬件上。
- **利用率高就说明模型层最优。** 利用率必须说明计数器与窗口；忙碌不等于有效产出，更不等于满足 SLO。

## 参考资料

- [vLLM v0.18.0 Architecture Overview](https://docs.vllm.ai/en/v0.18.0/design/arch_overview/)：引擎、worker、model runner 与模型对象边界。
- [PyTorch Device Management](https://docs.pytorch.org/docs/main/accelerator/device.html)：加速器后端包装设备运行时 API 的边界。
- 本书核验记录见[来源登记表](../../reference/source-registry.md)。
