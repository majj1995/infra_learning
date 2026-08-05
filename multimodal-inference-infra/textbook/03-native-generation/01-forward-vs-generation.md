# Forward 不等于 Generation：先画清职责边界

> **范围与状态。** 本章只把一次原生 model forward 组装成可读的单进程生成策略，不包含请求队列、动态调度、网络输出或设备内存分配。源码和无依赖替身测试为 `Syntax/Logic Checked`；当前环境没有 PyTorch，因此没有声称真实 CPU tensor 已运行。

## 学习目标

- 区分模型层输出 logits/cache 与生成策略选择、追加、停止的职责。
- 说出一次自回归 step 的六个显式状态变化。
- 不把 lab 内部计时误写成 TTFT、ITL 或 TPOT。

## 为什么存在

`forward()` 只回答“给定张量与已有状态，下一位置各词表 ID 的分数和新状态是什么”。完整 generation 还要选末位置 logits、执行 greedy/sampling、把 token 追加到序列、扩展 mask/position、保存 cache，并检查 EOS/预算。把这些都叫“模型行为”，会让模型层、generation policy 与服务引擎的边界消失。

## 输入

本书复用固定请求：文本/控制位置 `96`、视觉位置 `384`，所以语言侧 `input_ids/attention_mask=[1,480]`，预算来自 [canonical_request.py](../../labs/common/canonical_request.py) 的 `max_new_tokens=32`。lab 接收已经处理好的张量、可调用模型、预算和 `eos_token_id`；processor/tokenizer 不在两个 loop 内。batch row 必须无 padding 或采用左 padding（`0…0,1…1` mask），确保 `logits[:,-1,:]` 对应有效 prompt token；右 padding 在第一次 forward 前被拒绝。

## 计算过程

一次 step 明确执行：构造 model input 与 `cache_position` → model forward → 取 `logits[:,-1,:]` → 选择 token → append token 与 mask → 记录位置/cache → append 后检查 EOS。naïve 路径每次把全部历史重送；cached 路径只在 Prefill 发送全部上下文，随后每次只发一个尚未写入 cache 的 token。

模型层负责 logits 和（启用时）新 KV；[sampling.py](../../labs/native_generation/sampling.py) 负责选择策略；[generate.py](../../labs/native_generation/generate.py) 负责本地状态机。真正服务系统还需处理多请求生命周期、调度、流式协议和资源管理，本 lab 不冒充这些能力。

## 输出

两个 loop 返回增长后的 `[B,S+N]` token 张量与 `GenerationStep` 列表。每步记录 batch 第一行的 `token_id`、追加位置、被选择的 `[B,V]` logits shape、forward 后且本轮 token 回填前的 cache 长度，以及 lab 内“forward + 本地选择/更新”的耗时。

该 `elapsed_ms` 没有请求到达、排队、网络 emit 或协议 done 事件，所以不是 [metrics.md](../../reference/metrics.md) 定义的 TTFT/ITL/TPOT/E2E。

## 图解

```mermaid
flowchart LR
    I[已处理张量<br/>input_ids + mask] --> F[model forward<br/>logits + optional KV]
    F --> L[取末位置 logits<br/>B×V]
    L --> P[greedy_token / sample_token]
    P --> A[append token + mask<br/>更新 position/cache 引用]
    A --> S{EOS 或预算结束?}
    S -->|否| F
    S -->|是| O[返回序列 + GenerationStep]
    click F "../../labs/native_generation/generate.py#generate_naive" "查看 generate_naive"
    click L "../../labs/native_generation/generate.py#generate_cached" "查看 generate_cached"
    click P "../../labs/native_generation/sampling.py#greedy_token" "查看 token policy"
    click A "../../labs/native_generation/generate.py#_append_attention" "查看 mask append"
    click S "../../labs/native_generation/generate.py#_all_tokens_equal" "查看停止检查"
```

图中 `F` 是模型边界，`P/A/S` 是 generation policy/本地编排；可点击节点直接落到 lab 函数。

## 源码入口

- 两条 loop：[generate.py](../../labs/native_generation/generate.py)
- token 选择：[sampling.py](../../labs/native_generation/sampling.py)
- 固定请求：[canonical_request.py](../../labs/common/canonical_request.py)

## 实验

状态：`Syntax/Logic Checked`。运行 `.venv/bin/python -m pytest tests/test_generation.py tests/test_sampling.py -v`。当前机器用 list-backed tensor 替身审计状态变化；装有兼容 CPU PyTorch 的环境应再运行同一公开 API 的真实 tensor 测试。

## 常见误区

- 把 logits 当概率；softmax 之前它只是未归一化分数。
- 说 forward 自动 append token 或检查 EOS；这些都发生在调用方。
- 把 `GenerationStep.elapsed_ms` 当服务 ITL；其边界完全不同。
- 把这个单进程静态 loop 称为推理引擎；它没有请求级编排能力。
- 给 decoder-only batch 使用右 padding；本 lab 只接受无 padding或左 padding。

## 参考资料

- 术语边界见[术语表](../../reference/glossary.md)。
- shape、cache 与指标口径见[公式表](../../reference/formulas.md)。
- 官方依据与固定版本见[来源登记表](../../reference/source-registry.md)。
