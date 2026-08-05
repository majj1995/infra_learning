# 请求与 Token 模型：把图文输入变成可调度工作

## 学习目标

- 区分 request、sequence、text token、visual token、batch 和 cache block。
- 从固定图文请求推导模型输入长度，而不把词、像素和 Token 混为一谈。
- 解释业务批、调度批和张量批为何可能不同。

## 为什么存在

服务入口看到“一个图文请求”，模型看到的却是带位置的嵌入序列，引擎还会把不同请求的部分工作拼入一次执行。若只报告“batch=8”或“输入 480 Token”，就无法判断它是八个请求、八条候选序列，还是某一步总共调度了八个 Token。

## 输入

固定请求由一张图片、一个英文提示词和生成控制组成。为了贯穿本章及后续性能公式，本书给它建立一条**演算记录**：

- 教学演算假设的文本与控制 Token：`N_text=96 token`；
- 视觉网格：`(grid_t, grid_h, grid_w)=(1,32,48)`；
- 空间合并边长：`spatial_merge_size=2`；
- 生成结果：`N_out=5 token`，不超过固定请求的 `max_new_tokens=32`。

`N_text=96` 是用于手算的假设值，不是处理器实测，不宣称某个尚未锁定 revision 的 Qwen 处理器一定给出该数字。[实际模型追踪](../02-qwen-vl-native-model/05-end-to-end-tensor-trace.md)必须重新记录处理器输出；视觉 Token 的演算则直接复用[通用形状 helper](../../labs/common/shape_math.py)。

## 计算过程

### 六个稳定术语

| 术语 | 定义 | 单位与边界 | 常见计数错误 | 主要影响层 |
| --- | --- | --- | --- | --- |
| 请求（request） | 客户端提交的一次服务工作，含媒体、文本、生成参数和请求 ID | `request`；从约定的到达事件到最终完成/失败 | `n>1` 的多候选输出仍只按一条 sequence；重试被重复算成功 | 引擎入口、调度、服务指标 |
| 序列（sequence） | 模型按位置处理的一条 Token 历史及其生成分支 | `token/sequence`；从首个模型输入位置到当前生成位置 | 把 request 和 sequence 永远当成一对一；忽略 beam/并行采样 | 模型、引擎 |
| 文本 Token（text token） | 文本/控制内容经当前 tokenizer 和模板映射出的离散 ID/位置 | `token`；必须注明 tokenizer、revision、模板和是否含 special token | 把字符数或词数当 Token 数；跨 tokenizer 比较 | 模型处理器 |
| 视觉 Token（visual token） | 媒体经当前视觉处理器和编码路径形成、占据语言侧序列位置的视觉表示 | `token`；边界在处理器报告的视觉网格与合并规则之后 | 按像素数直接计 Token；漏掉时间维或空间 merge | 模型处理器、模型架构 |
| 批（batch） | 某一明确边界内共同处理的工作集合 | `request/batch`、`sequence/batch` 或 `token/step`；必须写限定词 | 把并发、最大批配置和每一步实际批混为一数 | 引擎调度、后端 |
| Cache block | KV Cache 中按固定 Token 容量分配和映射的页/块 | `block` 与 `token/block`；边界是特定引擎的 KV 分配器 | 把逻辑块数直接当物理字节；漏尾块内部碎片、层/头维 | 引擎缓存、后端内存布局 |

文本 Token 只由 tokenizer 决定，视觉 Token 还依赖图像预处理、patch/grid 和 merge。二者进入统一的语言侧位置后都增加上下文长度，但其前置计算成本并不相同。

### 固定请求的输入长度

按[通用张量基线](../../reference/tensor-shapes.md)：

```text
N_visual = grid_t × (grid_h / merge) × (grid_w / merge)
         = 1 × (32 / 2) × (48 / 2)
         = 384 token

N_input  = N_text + N_visual
         = 96 token + 384 token
         = 480 token
```

单位 `token` 表示模型序列位置，不可与 `byte` 相加。若处理器另加模板 Token，必须先计入 `N_text`，不能在总长度外再暗加一次。

## 输出

输入处理的可审计输出至少包含：`request_id`、模型/处理器 revision、文本 Token 数、每个媒体项的网格与视觉 Token 数、总输入序列长度、请求的序列数，以及调度时实际加入各步的 request/sequence/token 数。

## 图解

```mermaid
flowchart LR
    A[固定 request<br/>图片 + prompt + 生成参数]
    B[文本模板与 tokenizer]
    C[图像预处理与视觉编码入口]
    D[96 text/control tokens]
    E[1×32×48 grid<br/>merge 2×2]
    F[384 visual tokens]
    G[单条输入 sequence<br/>480 token]
    H[引擎调度]
    I[某一步 execution batch<br/>来自一个或多个 sequence]
    J[按 token 容量映射 KV blocks]
    A --> B --> D --> G
    A --> C --> E --> F --> G
    G --> H --> I --> J
```

**图 1-2　从请求到 Token、批与 Cache block。** 先从左侧 request 分叉读取：文本走上路形成 96 个文本/控制 Token，图片走下路经网格与合并形成 384 个视觉 Token；两路在单条 480 Token sequence 汇合。再向右读，引擎按每一步的预算把 sequence 的部分工作组成 execution batch，并把历史位置映射到 KV blocks。图中没有把一个 request 固定等同于一个 batch。

## 源码入口

- 固定请求：[labs/common/canonical_request.py](../../labs/common/canonical_request.py)
- 视觉 Token 与 KV 纯计算：[labs/common/shape_math.py](../../labs/common/shape_math.py)
- 稳定定义：[reference/glossary.md](../../reference/glossary.md)
- 公式约束：[reference/formulas.md](../../reference/formulas.md)

## 实验

状态：`Syntax/Logic Checked`。运行 helper 验证视觉 Token 数：

```bash
cd multimodal-inference-infra
.venv/bin/python - <<'PY'
from labs.common.shape_math import merged_visual_tokens
print(merged_visual_tokens(1, 32, 48, 2))
PY
```

预期输出 `384`。这个实验验证整数整除和时间维计数，不验证模型实际预处理器；后者状态仍是 `Hardware Required` 或后续指定环境中的 `Verified`。

## 常见误区

- **Token 是单词。** 子词、标点、控制符都可能各占一个或多个 Token。
- **视觉 Token 等于 patch 数。** 空间合并、时间维和模型修订版都会改变最终数量。
- **batch size 是唯一数值。** 请求批、序列批、每步 Token 预算和张量第一维必须分别命名。
- **cache block 是操作系统页。** 这里指引擎的 KV 逻辑分配单位；它的物理布局与额外开销由实现决定。

## 参考资料

- [Transformers v5.0.0 Tokenizer](https://huggingface.co/docs/transformers/v5.0.0/main_classes/tokenizer)：sequence、batch、`input_ids`、padding 与 special token 的官方接口。
- [vLLM Paged Attention](https://docs.vllm.ai/en/v0.18.0/design/paged_attention/)：KV 数据按固定 `BLOCK_SIZE` Token 拆分的实现定义。
- 本书所有外部断言的核验日期见[来源登记表](../../reference/source-registry.md)。
