# Qwen2.5-VL 单次 Forward 追踪：从 Processor 到 Logits/KV

> **验证声明。** 本章的 `[1,32,48]` 等数值来自全书统一的 [`Teaching Shape Record`](../../reference/tensor-shapes.md)，不是本机权重实测。本地只验证了单次 forward CLI 的 import/`--help`、snapshot 与 JSON schema；真实 Qwen2.5-VL forward 状态为 `Hardware Required`。工具只调用原生 Transformers，不经过 vLLM。多步 Prefill/Decode 与最终文本属于 [Part 3](../03-native-generation/01-forward-vs-generation.md)。

## 学习目标

- 沿一条调用链定位 processor、vision merger、融合序列、decoder 层和 logits。
- 使用稳定 JSON 区分“预期 shape”“实际 observation”和“验证状态”。
- 理解 hook 为什么必须按显式模块名注册并在 `finally` 移除。

## 为什么存在

只打印最终文本无法定位视觉 Token 数错、fusion 错位、某层 dtype 变化或 logits 异常。另一方面，无边界地保存完整 activation 会制造巨型文件并泄露输入。这个 lab 在源设备上先截取最多 8 个样本值，统计也在源设备归约后只搬 scalar；截断窗口中的 NaN/Inf 不逐值写入 `sample`，非有限统计写为 `null`。它提供证据链，不是 profiler，也不替代正确性评测。

## 调用入口

```bash
cd multimodal-inference-infra
python -m labs.model_trace.trace_qwen_vl \
  --model Qwen/Qwen2.5-VL-7B-Instruct \
  --revision cc594898137f460bfe9f0759e9844b3ce807cfb5 \
  --image PATH \
  --prompt TEXT \
  --output trace.json
```

可用 `--layers 0,-1` 选择 decoder 层，负索引从末层计。CLI 明确拒绝非 `qwen2_5_vl` 的 model type；版本演进章的结构差异不能靠这个工具“碰运气”追踪。

本章的模型边界到一次 native forward 返回末位置 logits 与 KV 为止；JSON 只保存 bounded logits observations，不展开或序列化 KV tensor。若要继续选择 Token 并追踪固定 PNG 的多步生成，请转到 [Part 3 的 forward/generation 边界](../03-native-generation/01-forward-vs-generation.md)和 [Prefill/Decode 状态机](../03-native-generation/05-prefill-decode-and-batching.md)。

## 关键对象

### 组件 A：`TensorSnapshot` / `make_snapshot`

- **为什么存在：** 将任意 tensor-like 对象压缩成可审计、稳定、JSON-safe 的小记录。
- **输入与形状：** 任意带 `shape/dtype/device` 的对象；只复制前 `max_values` 个展平值。
- **运算与公式：** `detach→flatten→slice(on device)→cpu(sample only)`；min/max/mean 在源设备归约，各自只把 scalar 搬 CPU。截断窗口中的非有限 sample 值被省略，非有限或不受支持的统计稳定降级为 `null`；因此 `sample` 始终只含有限浮点数。
- **参数与计算量：** 无参数；sample 设备到主机传输和内存均为 `O(max_values)`。reduction 仍扫描 `O(numel)` 并可能同步设备，因此它不是零开销 profiler，但不会为了统计复制整张 activation。
- **输出与去向：** `TensorSnapshot(name,shape,dtype,device,minimum,maximum,mean,sample)`，再进入 trace JSON；这与 lab brief 的公开接口完全一致。
- **源码定位：** [snapshot.py](../../labs/model_trace/snapshot.py) 的 `make_snapshot`。
- **可观测中间值：** snapshot 自身就是边界；稳定 JSON 使用排序 key 与 `allow_nan=False`，数值发散仍能落盘而不会二次序列化失败。

### 组件 B：显式 module hooks

- **为什么存在：** merger 输出和 decoder 层边界不都出现在最终 ModelOutput 中，需要非侵入式观测。
- **输入与形状：** 精确名称 `model.visual.merger`、始终用于融合边界的 `model.language_model.layers.0`，以及 `--layers` 选中的每一层；不是按类名模糊搜索。
- **运算与公式：** merger hook 取 output；每个被观察的 decoder layer 只注册一个 hook。layer 0 的 input snapshot 同时复用于 `fused_input_sequence` 与所选层记录，避免默认选择 layer 0 时重复扫描/采样；即使用户只选择 layer 2，也不会把 layer 2 的中途 hidden state 写成 fused sequence。
- **参数与计算量：** 无参数；snapshot reduction 带来额外同步/拷贝，追踪结果不可当性能基准。
- **输出与去向：** `merged_vision_features`、`fused_input_sequence`、`decoder_layers` 三段 JSON。
- **源码定位：** `trace_qwen_vl.py::_register_trace_hooks`。
- **可观测中间值：** hook 名、shape、统计。缺少任一显式名字立即报错，防止 revision 漂移后静默钩错层。

### 组件 C：trace document 与 validation

- **为什么存在：** 在加载权重前建立完整 schema，并让“未运行”与“通过检查”机器可辨。
- **输入与形状：** model ID/requested+resolved revision、framework version、processor outputs、hook observations 与 logical/materialized logits。
- **运算与公式：** `execution.status` 独立记录 `Not Started/Running/Succeeded/Failed`；`validation.checks` 同时核验 pinned model ID、requested/resolved commit、Transformers `5.9.0`、model type/class、所有必需 model observations 与 fused/layer/logits shape。还检查 `placeholder_count=Σprod(grid)/m²=merger_output.shape[0]`；只有 execution 成功且全部 check 为 true 才写 `Verified`。
- **参数与计算量：** 无模型参数；JSON 大小由固定字段与有界 sample 决定。
- **输出与去向：** `trace.json`，供人工 diff 或后续诊断脚本读取。其他 Qwen2.5-VL revision 可以执行，但即使 forward 成功，也因 baseline check 不匹配而只能是 `Syntax/Logic Checked`，不能冒充本教材 pinned execution。
- **源码定位：** `new_trace_document`、`_record_shape_checks`、`finalize_trace_validation`、`_record_failure` 与 `write_trace`。
- **可观测中间值：** `software` 记录实际成功导入的 Python/Torch/Transformers，`model` 记录已脱敏 ID、requested revision 与 resolved commit，`execution.error` 只记录受控 stage、异常类型与通用消息；不写完整 prompt、异常原文或本地图片/checkpoint 路径。

## 执行时序

1. argparse 在纯标准库环境工作；外层先建立完整 schema，并原子写一份 `Not Started / Hardware Required` 初始 trace。
2. `run_trace` 按受控 stage 延迟 import Torch/Transformers，再校验输入、加载 processor/model；每成功导入一个 framework 就立即记录版本。
3. processor 生成输入，记录有界 processor snapshots 与小型 grid 原值。
4. model type 校验后，按 decoder 层数解析 `0,-1`，注册显式 hooks。
5. 在 `torch.inference_mode()` 中只做一次 native forward，并传 `logits_to_keep=1`；无 sampling loop，也不物化 `[B,S,V]` 完整 logits。
6. 无论 forward 成功或抛异常，都在 `finally` 调用每个 handle 的 `remove()`。
7. 对唯一 materialized 的末位置 logits 做 bounded snapshot；本章的 forward→logits/KV 边界到此结束，再运行 baseline/完整性 checks 并原子替换目标 JSON。
8. 任一阶段异常都由外层改写为脱敏失败记录并返回非零；最终写失败会记录 `write_trace` 并重试，持续性文件系统故障时仍保留最初的有效 schema。

本章在此结束，不定义下一轮 token append、停止条件或 Decode 状态。完整 generation 的状态转移以 [Part 3](../03-native-generation/05-prefill-decode-and-batching.md) 为唯一叙述入口。

## 状态变化

| 时点 | trace 状态 | 不变量/变化 |
| --- | --- | --- |
| schema 创建并初次落盘 | execution=`Not Started`；validation=`Hardware Required` | 所有必需字段已存在，观测为空 |
| runtime/processor | execution=`Running` + 当前 stage | 每个已导入版本和 input/grid snapshots 逐步加入 |
| hooks 活跃 | 仅 forward 作用域 | module tree 不改变；handle 是临时状态 |
| forward 完成 | 候选 observations | merger、fused、layer、logits 已填 |
| `finally` | hooks 全移除 | 后续模型调用不会重复写 trace |
| checks 全通过 | execution=`Succeeded`；validation=`Verified` | 精确 pinned baseline 与全部 trace 不变量通过；仍不代表答案质量 |
| 任一阶段失败 | execution=`Failed`；validation=`Hardware Required` | 记录脱敏 stage/type/message，原子落盘并返回非零 |

## 输出与观测

本章关注的 trace 段包含：`processor_outputs`、`vision_grid_metadata`、`merged_vision_features`、`fused_input_sequence`、`decoder_layers`、`final_logits`、`software`、`execution`、`validation` 与 model metadata。

单次 model forward 的输出边界是末位置 logits 与返回的 KV；trace 只持久化 bounded tensor/logits observations，不把 KV 内容写入 JSON。Token 选择、多步 generation trace 的字段和停止语义见 [Part 3](../03-native-generation/01-forward-vs-generation.md)。

教学 shape 账本如下；真实值以 JSON 为准：

| 阶段 | Teaching Shape Record | 关系 |
| --- | --- | --- |
| pixel patches | `[1536,1176]` | `1536=1×32×48` |
| patch embedding / ViT | `[1536,1280]` | raw patch 数不变 |
| merger | `[384,3584]` | `1536/2²` |
| fused sequence | `[1,480,3584]` | `96+384` 个位置 |
| each decoder layer | `[1,480,3584]` | residual 保持 shape |
| logical full logits | `[1,480,152064]` | 只记录理论 shape，不物化 |
| materialized logits | `[1,1,152064]` | `logits_to_keep=1` 的实际模型输出 |
| final-position logits snapshot | `[1,152064]` | 单次 forward 的 logits 观测；sample 有界 |

## 图解

```mermaid
flowchart LR
    IMG[图片<br/>448×672×3] -->|切成 1536 patch| PV[pixel_values<br/>1536×1176]
    PV -->|Conv3d| VIT[ViT 隐藏<br/>1536×1280]
    VIT -->|2×2 merger| VE[视觉流<br/>384×3584]
    TXT[文本/控制流<br/>96 positions] --> FUSE[masked_scatter 后统一流<br/>480×3584]
    VE -->|替换 384 占位| FUSE
    FUSE -->|28 decoder layers| HS[隐藏流<br/>480×3584]
    HS -->|logits_to_keep=1<br/>切最后 hidden position| KEEP[隐藏切片<br/>1×3584]
    KEEP -->|lm_head| LOG[实际 logits 流<br/>1×152064]
    HS -.->|仅记录 logical shape<br/>不物化| FULL[逻辑 full logits<br/>480×152064]
    LOG --> LAST[末位置 snapshot<br/>1×152064]
    linkStyle 0,1,2 stroke-width:5px
    linkStyle 3 stroke-width:2px
    linkStyle 4 stroke-width:5px
    linkStyle 5,6 stroke-width:7px
    linkStyle 7,8,9 stroke-width:2px
```

**图 2-9　Sankey-style 张量流。** 线宽只帮助辨认“位置流量”收缩/汇合，不代表字节的精确比例；每条边上的 shape 才是可计算证据。

```mermaid
sequenceDiagram
    participant C as trace_qwen_vl.main
    participant R as run_trace
    participant P as Qwen2_5_VLProcessor.apply_chat_template
    participant H as explicit forward hooks
    participant M as Qwen2_5_VLForConditionalGeneration.forward
    participant J as write_trace
    C->>J: atomic initial schema
    C->>R: args + mutable trace
    R->>P: image path + prompt
    P-->>R: processor tensors + image_grid_thw
    R->>H: register exact merger/layer names
    R->>M: native forward(use_cache=True, logits_to_keep=1)
    M->>H: merger output / layer inputs and outputs
    H-->>R: bounded TensorSnapshot records
    M-->>R: one-position logits + past_key_values
    R->>H: finally remove every handle
    R->>R: snapshot last logits; run baseline + completeness checks
    R-->>C: succeeded trace or controlled-stage exception
    C->>J: atomic final or redacted error trace
```

**图 2-10　跨函数执行时序。** hook 生命周期包住且只包住 model forward；清理不依赖 forward 成功。

## 源码入口

- CLI：[labs/model_trace/trace_qwen_vl.py](../../labs/model_trace/trace_qwen_vl.py)
- Snapshot：[labs/model_trace/snapshot.py](../../labs/model_trace/snapshot.py)
- 单元测试：[tests/test_snapshot.py](../../tests/test_snapshot.py)
- 跨章继续：[Part 3 完整原生生成](../03-native-generation/01-forward-vs-generation.md)
- 证据：[reference/source-registry.md](../../reference/source-registry.md)

## 实验

本地已执行的 `Syntax/Logic Checked` 项目：

```bash
cd multimodal-inference-infra
.venv/bin/python -m pytest tests/test_snapshot.py tests/test_trace_cli.py \
  tests/test_shape_math.py -v
.venv/bin/python -m labs.model_trace.trace_qwen_vl --help
```

真实运行 `Hardware Required`：需要 PyTorch、Transformers `v5.9.0`、约 16 GB 权重及足够设备/主存；本仓库不自动下载。单次 forward 成功时只写实际 processor grid 与 bounded observations；失败时写脱敏失败类型，不把 Teaching Shape Record 写成 observation。完整 runner 的实验命令只在 Part 3 给出。

## 常见误区

- 把 hook trace 当无开销 profiler；源设备 reduction 与 scalar 搬运仍可能同步设备。
- 看到 `max_values=8` 就认为统计没有全张量成本；sample 搬运有界，但源设备 reduction 仍扫描全部元素。
- hook 使用“第一个包含 layer 的名字”；revision 漂移时可能静默错误，本工具只认显式名称。
- forward 抛错就跳过清理；`finally` 是不污染后续调用的必要条件。
- `Verified` 被理解为“任意 Qwen2.5-VL 都可用”或答案正确；它只说明这次 pinned revision/framework 和声明的完整结构检查通过。

## 参考资料

- [Transformers v5.9.0 Qwen2.5-VL 原生 forward](https://github.com/huggingface/transformers/blob/v5.9.0/src/transformers/models/qwen2_5_vl/modeling_qwen2_5_vl.py)
- [固定模型 revision](https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct/tree/cc594898137f460bfe9f0759e9844b3ce807cfb5)
- 访问与断言映射见[来源登记表](../../reference/source-registry.md)。
