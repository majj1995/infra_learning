# 多模态 Encoder 复用与多卡通信边界

## 学习目标

- 把重复图像的 encoder 重算与文本 Prefix Cache 分开定位。
- 从“单卡放不下/吞吐不够”推导并行边界，而不是默认多卡更快。
- 为 GPU/NPU 分别列出必须实测的缓存一致性与 collective 风险。

## 为什么存在

Task 5 只对语言生成 loop 做调度抽象；真实 VLM 请求在语言 Prefill 前还有媒体解析、processor、vision/audio encoder 和融合。多个请求复用同一图像时，若每次都重跑 encoder，会重复占用算力与传输；模型或 KV 放不进一张卡时又必须切分，但 tensor/pipeline parallel 会引入 collective 或 stage bubble。两类问题都不能靠“扩大 continuous batch”自动消失。

## 输入

案例 workload 包含相同媒体内容 hash 的多轮问答、不同文本 suffix、模型/权重 revision、processor 参数、LoRA 身份、媒体尺寸与并发到达；分布式身份还包括设备数、节点拓扑、TP/PP 配置和通信后端。缺少这些字段时，cache hit 与多卡性能都不可复现。

## 计算过程

### 问题到机制案例

| 推导项 | 本案例 |
| --- | --- |
| Baseline path | 原生 VLM 每请求执行 processor→vision encoder→merge→language Prefill/Decode；Task 5 generation loop 不保存跨请求 encoder outputs，也只假设一个执行设备。 |
| Workload | N 个请求复用同一高分辨率图像但问题不同；目标模型/并发 KV 超过单卡容量，需要多卡。 |
| Metric | processor/encoder/prefill/decode 分段时间、encoder cache hit、TTFT/E2E、峰值内存、collective bytes/time、stage idle 与 goodput。 |
| Root cause | 媒体身份与 encoder output 生命周期未跨请求管理；模型/激活/KV 切分后产生新的通信依赖。 |
| vLLM design objective | 以安全媒体身份复用可复用的处理/encoder 结果，并用 TP/PP 等策略跨设备承载模型，同时暴露通信成本。 |
| Data structure | mm hash→processed item/encoder feature cache；per-request multimodal feature spec；TP group、PP stages 与 rank-local model/KV state。 |
| Algorithm | 请求先查 mm cache：hit 用 cached feature，miss 执行 encoder 后写入；模型执行按 TP 切 tensor collective、按 PP 传 stage activation。 |
| Trade-off | cache 降低重复编码但占内存并增加一致性/淘汰；并行扩大容量/潜在吞吐，却增加通信、同步、bubble 与运维复杂度。 |
| Failure boundary | 媒体/processor/权重身份变化、缓存淘汰或容量不足会 miss；慢链路、负载不均、小 batch、跨节点拓扑可令多卡更慢。 |
| GPU/NPU consideration | vLLM core 目标不等于 vLLM-Ascend 已具备同一实现；GPU 的 NCCL/NVLink/PCIe 与 NPU 的 HCCL/片间链路、算子/图支持必须按版本分别验证。 |
| Comparison experiment | cache on/off × 1/多卡；固定媒体 hash、文本 suffix 和 offered load，分别报告 encoder 次数、TTFT、吞吐、内存、collective 时间及正确性。 |

vLLM v0.18.0 官方多模态 cache API 描述 P0 frontend 与 P1 core 的镜像 cache 流程，receiver 能用 `mm_hash` 更新 features 为 cached encoder outputs；官方并行指南支持分布式 TP/PP，并明确建议按模型能否放入单 GPU/单节点选择策略。本章只用这些事实解释目标，不展开进程对象和调用链。

## 输出

正确输出首先是与无缓存、单卡参考路径一致的 token/质量结果；性能输出再包含 cache hit/miss、encoder 调用数、分段延迟、rank 级内存和通信。只报“2 卡比 1 卡快”既无法区分容量与速度，也无法定位 collective 或 stage imbalance。

## 图解

```mermaid
flowchart LR
    R1[request 1 same image hash] --> LOOK{encoder cache}
    LOOK -->|miss| ENC[vision encoder]
    ENC --> STORE[store feature by safe identity]
    STORE --> L1[language Prefill and Decode]
    R2[request 2 same image hash] --> LOOK2{encoder cache}
    LOOK2 -->|hit| REUSE[reuse cached encoder output]
    REUSE --> L2[different text suffix]
    CHANGE[weight processor media identity changes] -->|new key or invalidate| ENC
    click LOOK "../../reference/source-registry.md" "查看 v0.18.0 多模态 cache 证据"
```

```mermaid
flowchart LR
    IN[request batch] --> TP0[TP rank 0 shard]
    IN --> TP1[TP rank 1 shard]
    TP0 <-->|collective boundary| TP1
    TP0 --> PP0[PP stage 0]
    TP1 --> PP0
    PP0 -->|activation transfer| PP1[PP stage 1]
    PP1 --> OUT[logits and outputs]
    NCCL[GPU NCCL topology] -.measured separately.-> TP0
    HCCL[NPU HCCL topology] -.measured separately.-> TP1
    click TP0 "../../reference/source-registry.md" "查看 TP PP 官方依据"
```

第一图强调 cache key 与失效；第二图只标通信边界，不声称 GPU 与 NPU 使用相同 collective 实现。

## 源码入口

- 纯 scheduling 对照：[simulator.py](../../labs/scheduling_simulator/simulator.py)
- 原生视觉 encoder 计算：[02-vision-encoder.md](../02-qwen-vl-native-model/02-vision-encoder.md)
- 固定请求身份：[canonical_request.py](../../labs/common/canonical_request.py)

## 实验

状态：`Hardware Required`。本章图与实验矩阵已完成 `Syntax/Logic Checked`，但 encoder cache 和 TP/PP 未在本 lab 执行。实测必须固定媒体 bytes/hash、processor、权重 revision、并行配置与拓扑，并进行 cache on/off 的输出一致性检查。

## 常见误区

- Prefix Cache 与 encoder cache 是同一个对象；前者复用语言 KV blocks，后者复用多模态处理/encoder features。
- 相同 URL 就是相同媒体；内容、解码、resize、processor 和模型身份都可能改变结果。
- 多卡必然降低单请求延迟；collective、pipeline bubble 和小 batch 可抵消收益。
- vLLM 的 GPU 文档能证明 Ascend 行为；vLLM-Ascend、torch_npu、CANN/HCCL 必须独立取证。
- cache hit 后无需正确性回归；权重/processor 更新若未失效会产生 stale feature 风险。

## 参考资料

- vLLM v0.18.0 multimodal cache 与 Parallelism and Scaling 依据见[来源登记表](../../reference/source-registry.md)。
- 模型原生 encoder 与融合边界回看[视觉编码器](../02-qwen-vl-native-model/02-vision-encoder.md)。
