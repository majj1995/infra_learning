# Qwen2.5-VL 端到端追踪：从固定 raster 到最终 Token

> **验证声明。** 本章的 `[1,32,48]` 等数值来自全书统一的 [`Teaching Shape Record`](../../reference/tensor-shapes.md)，不是本机权重实测。本地已验证两个 CLI 的 import/`--help`、snapshot、generation state machine 与 JSON schema；真实 Qwen2.5-VL forward/generation 状态为 `Hardware Required`。工具只调用原生 Transformers，不经过 vLLM。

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

完整生成使用仓库内 fixed PNG、固定 prompt/seed/greedy/budget，无需重复传入图片或文本：

```bash
.qwen-venv/bin/python -m labs.native_generation.run_canonical_qwen \
  --root . \
  --model Qwen/Qwen2.5-VL-7B-Instruct \
  --revision cc594898137f460bfe9f0759e9844b3ce807cfb5 \
  --device auto \
  --output canonical-generation.json
```

此命令明确为 **Hardware Required**；本仓库没有执行或制造它的权重输出。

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
- **输入与形状：** model ID/requested+resolved revision、framework version、processor outputs、hook observations、logical/materialized logits 与 argmax ID。
- **运算与公式：** `execution.status` 独立记录 `Not Started/Running/Succeeded/Failed`；`validation.checks` 同时核验 pinned model ID、requested/resolved commit、Transformers `5.9.0`、model type/class、所有必需 observations，以及 fused/layer/logits/next-token shape。还检查 `placeholder_count=Σprod(grid)/m²=merger_output.shape[0]`；只有 execution 成功且全部 check 为 true 才写 `Verified`。
- **参数与计算量：** 无模型参数；JSON 大小由固定字段与有界 sample 决定。
- **输出与去向：** `trace.json`，供人工 diff 或后续诊断脚本读取。其他 Qwen2.5-VL revision 可以执行，但即使 forward 成功，也因 baseline check 不匹配而只能是 `Syntax/Logic Checked`，不能冒充本教材 pinned execution。
- **源码定位：** `new_trace_document`、`_record_shape_checks`、`finalize_trace_validation`、`_record_failure` 与 `write_trace`。
- **可观测中间值：** `software` 记录实际成功导入的 Python/Torch/Transformers，`model` 记录已脱敏 ID、requested revision 与 resolved commit，`execution.error` 只记录受控 stage、异常类型与通用消息；不写完整 prompt、异常原文或本地图片/checkpoint 路径。

### 组件 D：canonical generation trace

- **为什么存在：** 单次 forward 只证明“图文输入可产生一个 next token”，不能证明视觉输入只在 Prefill 消费、KV/MRoPE 在多步 Decode 正确推进，也没有最终停止结果。
- **输入与形状：** `CanonicalRequest` 指向真实 `480×288` PNG 并携带 identity/SHA-256；processor 返回实际 `input_ids/attention_mask/pixel_values/image_grid_thw/mm_token_type_ids`。
- **运算与公式：** `Qwen25VLCachedAdapter` 在 Prefill 调 `get_rope_index`，保存 `rope_deltas`；每次 Decode 强制 `input_shape=[B,1]`、`cache_after=cache_before+1`，且 model kwargs 中不允许视觉字段。
- **参数与计算量：** 不引入模型参数；只将每步标量、shape、输入 key 和 token 写入 trace，不保存完整 KV 或 activation。
- **输出与去向：** generation JSON 保存实际 grid、输入资产 identity/hash、每步 phase/input/attention/cache/position/token、最终 generated IDs/text 与 `eos|max_new_tokens` stop reason。
- **源码定位：** [run_canonical_qwen.py](../../labs/native_generation/run_canonical_qwen.py)、[qwen2_5_vl.py](../../labs/native_generation/qwen2_5_vl.py) 与 `generate_cached_result`。
- **可观测中间值：** Prefill/Decode 的 `model_input_keys` 让视觉泄漏可见；`position_ids_shape/rope_deltas_shape/cache_length_before/after` 让 stale state 不能伪装成功。

## 执行时序

1. argparse 在纯标准库环境工作；外层先建立完整 schema，并原子写一份 `Not Started / Hardware Required` 初始 trace。
2. `run_trace` 按受控 stage 延迟 import Torch/Transformers，再校验输入、加载 processor/model；每成功导入一个 framework 就立即记录版本。
3. processor 生成输入，记录有界 processor snapshots 与小型 grid 原值。
4. model type 校验后，按 decoder 层数解析 `0,-1`，注册显式 hooks。
5. 在 `torch.inference_mode()` 中只做一次 native forward，并传 `logits_to_keep=1`；无 sampling loop，也不物化 `[B,S,V]` 完整 logits。
6. 无论 forward 成功或抛异常，都在 `finally` 调用每个 handle 的 `remove()`。
7. 对唯一 materialized 的末位置 logits 做 snapshot 与 greedy argmax，再运行 baseline/完整性 checks，原子替换目标 JSON。
8. 任一阶段异常都由外层改写为脱敏失败记录并返回非零；最终写失败会记录 `write_trace` 并重试，持续性文件系统故障时仍保留最初的有效 schema。

完整 generation 复用同一 processor 入口，但在 Prefill 后进入独立 cached 状态机：`pixel/grid/type IDs` 不再传入，只有最新 token、完整 mask、cache、cache position 与 adapter 保存的 MRoPE delta 继续推进；EOS 或预算结束后才写最终文本与 stop reason。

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

trace 顶层固定包含：`processor_outputs`、`vision_grid_metadata`、`merged_vision_features`、`fused_input_sequence`、`decoder_layers`、`final_logits`、`selected_next_token`、`software`、`execution`、`validation` 与 model metadata。

generation trace 则固定包含 `request.image(identity/media_type/sha256/size)`、`processor.input_shapes/image_grid_thw`、逐步 `generation.steps`、`generated_token_ids/text/stop_reason`、model/software/execution/validation。两份 trace 可以使用同一输入关联，但前者面向层内 tensor snapshot，后者面向多步生成状态，不互相冒充。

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
| final-position logits snapshot | `[1,152064]` | 供 next-token policy；sample 有界 |
| selected ID | `[1]` | trace 的 greedy argmax |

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
    LAST -->|argmax| ID[next token ID<br/>1]
    linkStyle 0,1,2 stroke-width:5px
    linkStyle 3 stroke-width:2px
    linkStyle 4 stroke-width:5px
    linkStyle 5,6 stroke-width:7px
    linkStyle 7,8,9,10 stroke-width:2px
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
    R->>R: last logits -> greedy argmax; run baseline + completeness checks
    R-->>C: succeeded trace or controlled-stage exception
    C->>J: atomic final or redacted error trace
```

**图 2-10　跨函数执行时序。** hook 生命周期包住且只包住 model forward；清理不依赖 forward 成功。

```mermaid
sequenceDiagram
    participant C as run_canonical_qwen
    participant P as fixed processor/chat template
    participant A as Qwen25VLCachedAdapter
    participant L as generate_cached_result
    participant M as Qwen2.5-VL model
    participant J as generation JSON
    C->>P: PNG path + fixed prompt
    P-->>C: tensors + actual image_grid_thw
    C->>A: processor inputs
    C->>L: IDs + mask + adapter + greedy budget
    L->>A: prepare Prefill
    A->>M: full IDs + vision + 3D positions
    M-->>L: logits + cache + rope delta
    loop until EOS or max_new_tokens
        L->>A: prepare Decode with latest token
        A->>M: token[1,1] + full mask + past + MRoPE position
        M-->>L: logits + advanced cache
    end
    L-->>C: final IDs + steps + stop reason
    C->>P: decode generated IDs
    C->>J: asset hash + actual grid + steps + IDs/text/stop
```

**图 2-11　固定请求的完整原生生成闭环。** 唯一视觉计算发生在 Prefill；循环中的每个 Decode 都是单 Token，并复用 cache 与 adapter 维护的位置状态。

## 源码入口

- CLI：[labs/model_trace/trace_qwen_vl.py](../../labs/model_trace/trace_qwen_vl.py)
- 完整生成：[labs/native_generation/run_canonical_qwen.py](../../labs/native_generation/run_canonical_qwen.py)
- 专用 adapter：[labs/native_generation/qwen2_5_vl.py](../../labs/native_generation/qwen2_5_vl.py)
- Snapshot：[labs/model_trace/snapshot.py](../../labs/model_trace/snapshot.py)
- 单元测试：[tests/test_snapshot.py](../../tests/test_snapshot.py)
- 证据：[reference/source-registry.md](../../reference/source-registry.md)

## 实验

本地已执行的 `Syntax/Logic Checked` 项目：

```bash
cd multimodal-inference-infra
.venv/bin/python -m pytest tests/test_snapshot.py tests/test_trace_cli.py \
  tests/test_shape_math.py tests/test_qwen_canonical_generation.py -v
.venv/bin/python -m labs.model_trace.trace_qwen_vl --help
.venv/bin/python -m labs.native_generation.run_canonical_qwen --help
```

真实运行 `Hardware Required`：需要 PyTorch、Transformers `v5.9.0`、约 16 GB 权重及足够设备/主存；本仓库不自动下载。generation runner 成功时只写实际 processor grid 和逐步状态；失败时写脱敏失败类型，不把 Teaching Shape Record 写成 observation。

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
