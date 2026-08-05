# Qwen 多模态版本演进：证据边界先于架构类比

> **核验结论（2026-08-05）。** `Qwen3.5` 与 `Qwen3.6` 都已有 Qwen 官方发布、官方 Hugging Face 权重和 Transformers 类，不应标成传闻；但 Qwen3.6 官方仓库仍将 User Guide 标为 “coming soon”，Paper 链接未给出内容。因此本章只陈述其发布说明、固定 checkpoint config 和 Transformers `Qwen3_5*` 源码直接支持的结构，不从 Qwen3-VL 或 Qwen3.5 性能推断未公开设计。

## 学习目标

- 区分文本 `Qwen3`、视觉语言 `Qwen3-VL` 和原生多模态 `Qwen3.5/3.6`。
- 用模型 config/class 而不是版本号猜测结构。
- 判断哪些迁移结论可复用，哪些必须为新 revision 重做 trace。

## 为什么存在

“Qwen3 系列”不是一个固定模型图。Qwen3 最初发布的是文本 LLM；Qwen3-VL 随后加入视觉塔、DeepStack 与 interleaved MRoPE；Qwen3.5 又把文本 backbone 改为 Gated DeltaNet/全注意力混合；Qwen3.6 的已核验 27B checkpoint 仍复用 `qwen3_5` model type。若仅凭名称递增推断层数、patch size、cache 或 hook 名，会把相邻模型的事实写到错误版本。

## 输入

版本比较只接受四类一手证据：Qwen 官方模型仓库/模型卡、Qwen 官方发布说明、Qwen 技术报告、Transformers 官方 tag 源码。本章固定：

- Qwen2.5-VL-7B-Instruct `cc594898137f460bfe9f0759e9844b3ce807cfb5`；
- Qwen3-VL-8B-Instruct `60595ebc30ec8e3b1d3b9e65d4943ca011c0006a`；
- Qwen3.5-27B config 快照 `1185c8ebae06fc4081f5a9808d8db68c57f479e7`；
- Qwen3.6-27B config 快照 `0774bb84a25294dac0538c2bfc7abc08ae89d522`；
- Transformers `v5.9.0`，release commit `0a2757d`。

## 计算过程

### 组件 A：Qwen2.5-VL（本 Part 的可执行基线）

- **为什么存在：** 在 Qwen2-VL 基础上强化 native dynamic resolution、window attention 与视频绝对时间编码；本书选择其 7B 模型做完整逐层例。
- **输入与形状：** processor 输出 `p=14,p_t=2,m=2` 的网格；7B vision `D_v=1280,depth=32`，text `D=3584,L=28`。
- **运算与公式：** window/full ViT → `2×2` merger → placeholder replacement → chunked MRoPE → dense GQA decoder。
- **参数与计算量：** 视觉位置 `prod(grid)/4`；decoder 每层 dense attention，KV heads 为 4。具体手算见本 Part 前五章。
- **输出与去向：** logits 与 KV；外部 generation policy 选择 Token。
- **源码定位：** `Qwen2_5_VLForConditionalGeneration`、`Qwen2_5_VLModel`、`Qwen2_5_VisionTransformerPretrainedModel`。
- **可观测中间值：** 本任务 CLI 的显式 hook 名只适配这条 module tree。

### 组件 B：Qwen3 与 Qwen3-VL

- **为什么存在：** Qwen3（2025-04）是文本 dense/MoE LLM 家族；Qwen3-VL（2025-09 起发布，11 月技术报告）才是其视觉语言分支。把前者默认称为 VL 会凭空添加视觉塔。
- **输入与形状：** 固定 Qwen3-VL-8B config 使用 `p=16,p_t=2,m=2`、vision `D_v=1152,depth=27`、text `D=4096,L=36`，DeepStack 索引 `[8,16,24]`。
- **运算与公式：** Qwen3-VL 报告明确引入 enhanced interleaved-MRoPE、DeepStack 多层视觉特征注入和基于文本时间戳的视频对齐；它不是把 Qwen2.5-VL 类重命名。
- **参数与计算量：** patch 从 14 改 16 会改变同分辨率网格；DeepStack 还引入多层视觉特征通路。必须读取每个 checkpoint 的 dense/MoE config，不能用“8B”代替激活参数和总参数。
- **输出与去向：** `Qwen3VLForConditionalGeneration` 仍输出 logits/cache，但内部额外传递 `deepstack_features`。
- **源码定位：** Transformers `models/qwen3_vl/modeling_qwen3_vl.py`；报告 arXiv:2511.21631。
- **可观测中间值：** processor 网格、三个 DeepStack merger 输出、每次注入位置、interleaved MRoPE IDs；Qwen2.5 tracer 的 module names 不足。

### 组件 C：Qwen3.5 与 Qwen3.6（固定 dense 27B 证据）

- **为什么存在：** Qwen3.5 官方定位为 native multimodal foundation model，并把文本 token mixer 改为三层 Gated DeltaNet 配一层 full attention 的 3:1 混合；Qwen3.6 官方定位优先稳定性与现实效用。
- **输入与形状：** 两个固定 27B config 均声明 `Qwen3_5ForConditionalGeneration`、`model_type=qwen3_5`、`language_model_only=false`；vision `p=16,D_v=1152,depth=27,m=2,out=5120`，text `D=5120,L=64`，每第四层 full attention。
- **运算与公式：** linear-attention 层用 `Qwen3_5GatedDeltaNet` 状态而非标准 KV-only attention；full-attention 层用 24 query/4 KV heads、`head_dim=256`。固定 27B 是 dense 模型；不能把首发 397B-A17B 的 sparse MoE 结构套到 27B。
- **参数与计算量：** 线性层与 full-attention 层的状态/复杂度不同，[基础 KV 公式](../01-foundations/03-prefill-and-decode.md)中的“所有层统一 dense KV”假设不适用于全模型总缓存；必须按 `layer_types` 分项。两份 27B config 相同不证明所有 Qwen3.5/3.6 size 或未来 revision 相同。
- **输出与去向：** 同一 Transformers conditional-generation class 输出 logits 与混合 cache；Qwen3.6 的 chat template/post-training 行为可能变化，但这不是已证实的模型图变化。
- **源码定位：** Transformers `models/qwen3_5/modeling_qwen3_5.py::{Qwen3_5GatedDeltaNet,Qwen3_5Attention,Qwen3_5DecoderLayer,Qwen3_5ForConditionalGeneration}`。
- **可观测中间值：** `layer_types`、linear state、full-attention KV、vision merger、fused sequence。需要新 tracer，不能把 Qwen2.5 的 layer hook 与 cache 解释原样复用。

## 输出

### 版本演进矩阵

| 系列 / 固定证据 | 公开类型 | 视觉路径 | 位置/融合 | 文本 token mixer | 本书可迁移结论 | 证据边界 |
| --- | --- | --- | --- | --- | --- | --- |
| Qwen2.5-VL-7B | VLM | 32 层、`p14`、window + 4 full blocks、`m2` merger | placeholder replacement；chunked MRoPE | 28 层 dense GQA | 本 Part 全部 shape/源码名 | 仅固定 revision |
| Qwen3（原始发布） | 文本 LLM | 无 | 无视觉融合 | dense/MoE Transformer | 只能迁移通用 decoder 术语 | 不能称 Qwen3-VL |
| Qwen3-VL-8B | VLM | 27 层、`p16`、DeepStack `[8,16,24]` | enhanced interleaved-MRoPE；text timestamp | 36 层 dense GQA | 通用 `grid/m²` 思路 | hook、宽度、注入均需重做 |
| Qwen3.5-27B | native multimodal dense | 27 层、`p16`；固定 config 不启用 DeepStack indexes | early fusion；interleaved multimodal RoPE | 3 GDN : 1 full attention，64 层 | processor/grid 核验方法 | 不能套 dense-only KV 总式 |
| Qwen3.6-27B | native multimodal dense | config 与上列选定快照同字段 | `model_type=qwen3_5` | 同一 `Qwen3_5*` class/config pattern | 需按它自己的 revision trace | User Guide/Paper 未公开；不推断额外结构 |

## 图解

```mermaid
flowchart LR
    Q25[Qwen2.5-VL<br/>p14 / window ViT<br/>chunked MRoPE<br/>dense GQA]
    Q3[Qwen3<br/>文本 dense/MoE<br/>不是 VL]
    Q3VL[Qwen3-VL<br/>p16 / DeepStack<br/>interleaved MRoPE<br/>text timestamp]
    Q35[Qwen3.5<br/>native multimodal<br/>3 GDN : 1 full attention]
    Q36[Qwen3.6<br/>固定 27B 仍用 qwen3_5 class<br/>稳定性/实用性发布]
    Q25 -->|视觉语言架构继续演进| Q3VL
    Q3 -->|文本能力世代，不等于结构继承| Q3VL
    Q3VL -->|视觉编码设计可追溯<br/>文本 backbone 改为 hybrid| Q35
    Q35 -->|官方 27B config/class 直接证据| Q36
    B1[边界：Qwen3 文本版无视觉塔] -.-> Q3
    B2[边界：Qwen3.6 User Guide/Paper 未公开<br/>不从相邻版本补细节] -.-> Q36
```

**图 2-11　版本演进与证据边界矩阵。** 实线表示官方报告/config 能支持的关系，虚线框标出最容易越界的推断；版本号邻接不等于 module tree 兼容。

## 源码入口

- Qwen2.5 tracer：[labs/model_trace/trace_qwen_vl.py](../../labs/model_trace/trace_qwen_vl.py)
- 各 revision 与 claim-to-source：[reference/source-registry.md](../../reference/source-registry.md)
- 统一形状边界：[reference/tensor-shapes.md](../../reference/tensor-shapes.md)

## 实验

状态：`Syntax/Logic Checked`。版本审计的最小流程是读取 `config.json` 的 `architectures/model_type/text_config/vision_config`，再对照同一 Transformers tag 的类；若任一项不同，就停止复用 hook 和缓存公式。当前 CLI 对非 `qwen2_5_vl` 主动报错，这项保护可在无权重环境通过源码/CLI 参数逻辑检查；四套真实权重执行均为 `Hardware Required`。

## 常见误区

- “Qwen3”天然包含视觉；原始 Qwen3 官方发布是文本 LLM，Qwen3-VL 是独立后续家族。
- Qwen3.5/3.6 没有公开；截至核验日两者都有官方权重与发布说明。
- Qwen3.6 名称更新，所以模型 class 必然更新；固定 27B 明确仍是 `Qwen3_5ForConditionalGeneration`。
- Qwen3.5 全家都是 MoE；27B 固定 config 是 dense，MoE 结论只适用于相应 checkpoint。
- 相同 config 就证明训练数据、chat template、能力和数值完全相同；config 只能证明声明的计算图字段。

## 参考资料

- [Qwen3-VL 官方仓库固定提交](https://github.com/QwenLM/Qwen3-VL/tree/96588727e44c78b25ba03ea03b8e12f7e64fd0da)
- [Qwen3-VL 技术报告 v1](https://arxiv.org/abs/2511.21631v1)
- [Qwen3.5 官方发布：Towards Native Multimodal Agents](https://qwen.ai/blog?id=qwen3.5)
- [Qwen3.6 官方仓库固定提交](https://github.com/QwenLM/Qwen3.6/tree/0886e34d2d6947e631b8338088a1293862243300)
- [Transformers v5.9.0 Qwen3.5/3.6 文档](https://huggingface.co/docs/transformers/v5.9.0/model_doc/qwen3_5)
- 完整 revision、访问日期与可陈述范围见[来源登记表](../../reference/source-registry.md)。
