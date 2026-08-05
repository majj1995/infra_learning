# Qwen2.5-VL 端到端张量追踪：从 processor 到 next-token ID

> **验证声明。** 本章的 `[1,32,48]` 等数值是与 Task 2 相同的 `Teaching Shape Record`，不是本机权重实测。本地已验证 CLI import/`--help`、snapshot 与 JSON schema；真实 Qwen2.5-VL forward 状态为 `Hardware Required`。工具只调用原生 Transformers，不经过 vLLM。

## 学习目标

- 沿一条调用链定位 processor、vision merger、融合序列、decoder 层和 logits。
- 使用稳定 JSON 区分“预期 shape”“实际 observation”和“验证状态”。
- 理解 hook 为什么必须按显式模块名注册并在 `finally` 移除。

## 为什么存在

只打印最终文本无法定位视觉 Token 数错、fusion 错位、某层 dtype 变化或 logits 异常。另一方面，无边界地保存完整 activation 会制造巨型文件并泄露输入。这个 lab 只保存 shape、dtype、device、可选统计和最多 8 个样本值；它提供证据链，不是 profiler，也不替代正确性评测。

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

## 关键对象

### 组件 A：`TensorSnapshot` / `make_snapshot`

- **为什么存在：** 将任意 tensor-like 对象压缩成可审计、稳定、JSON-safe 的小记录。
- **输入与形状：** 任意带 `shape/dtype/device` 的对象；只复制前 `max_values` 个展平值。
- **运算与公式：** `detach→cpu→flatten→slice`；分别尝试 min/max/mean，后端不支持时该字段为 `null`。
- **参数与计算量：** 无参数；sample 内存 `O(max_values)`，但 reduction 仍扫描 `O(numel)`，因此它不是零开销 profiler。
- **输出与去向：** `TensorSnapshot(name,shape,dtype,device,minimum,maximum,mean,sample)`，再进入 trace JSON。
- **源码定位：** [snapshot.py](../../labs/model_trace/snapshot.py) 的 `make_snapshot`。
- **可观测中间值：** snapshot 自身就是边界；稳定 JSON 使用排序 key、禁止 NaN。

### 组件 B：显式 module hooks

- **为什么存在：** merger 输出和 decoder 层边界不都出现在最终 ModelOutput 中，需要非侵入式观测。
- **输入与形状：** 精确名称 `model.visual.merger`、始终用于融合边界的 `model.language_model.layers.0`，以及 `--layers` 选中的每一层；不是按类名模糊搜索。
- **运算与公式：** merger hook 取 output；layer 0 hook 固定取融合后的首层 input；所选 decoder hooks 分别取 input/output。即使用户只选择 layer 2，也不会把 layer 2 的中途 hidden state 写成 fused sequence。
- **参数与计算量：** 无参数；snapshot reduction 带来额外同步/拷贝，追踪结果不可当性能基准。
- **输出与去向：** `merged_vision_features`、`fused_input_sequence`、`decoder_layers` 三段 JSON。
- **源码定位：** `trace_qwen_vl.py::_register_trace_hooks`。
- **可观测中间值：** hook 名、shape、统计。缺少任一显式名字立即报错，防止 revision 漂移后静默钩错层。

### 组件 C：trace document 与 validation

- **为什么存在：** 在加载权重前建立完整 schema，并让“未运行”与“通过检查”机器可辨。
- **输入与形状：** model ID/revision、processor outputs、hook observations、final logits、argmax ID。
- **运算与公式：** 检查 `placeholder_count=Σprod(grid)/m²=merger_output.shape[0]`；只有实际 forward 完成且所有 shape check 通过才写 `Verified`。
- **参数与计算量：** 无模型参数；JSON 大小由固定字段与有界 sample 决定。
- **输出与去向：** `trace.json`，供人工 diff 或后续诊断脚本读取。
- **源码定位：** `new_trace_document`、`_record_shape_checks`、`write_trace`。
- **可观测中间值：** `software` 记录 Python/Torch/Transformers，`model` 记录 requested revision 与 resolved commit；本地未执行不能填写虚构版本。

## 执行时序

1. argparse 在纯标准库环境工作；只有 `run_trace` 才延迟 import Torch/Transformers。
2. processor 生成输入，立即在 CPU 侧记录 processor outputs 与 grid 原值。
3. model type 校验后，按 decoder 层数解析 `0,-1`，注册显式 hooks。
4. 在 `torch.inference_mode()` 中只做一次 native forward；无 sampling loop。
5. 无论成功或抛异常，都在 `finally` 调用每个 handle 的 `remove()`。
6. 对末位置 logits 做 snapshot，显式执行 greedy argmax，再进行 shape checks 和 JSON 写盘。

## 状态变化

| 时点 | trace 状态 | 不变量/变化 |
| --- | --- | --- |
| schema 创建 | `Hardware Required` | 所有必需字段已存在，观测为空 |
| processor 完成 | 仍未验证模型 | 新增 input/grid snapshots |
| hooks 活跃 | 仅 forward 作用域 | module tree 不改变；handle 是临时状态 |
| forward 完成 | 候选 observations | merger、fused、layer、logits 已填 |
| `finally` | hooks 全移除 | 后续模型调用不会重复写 trace |
| checks 通过 | `Verified` | 仅代表这次 forward 与两个 shape 等式通过，不代表答案质量 |

## 输出与观测

trace 顶层固定包含：`processor_outputs`、`vision_grid_metadata`、`merged_vision_features`、`fused_input_sequence`、`decoder_layers`、`final_logits`、`selected_next_token`、`software`、`validation` 与 model metadata。

教学 shape 账本如下；真实值以 JSON 为准：

| 阶段 | Teaching Shape Record | 关系 |
| --- | --- | --- |
| pixel patches | `[1536,1176]` | `1536=1×32×48` |
| patch embedding / ViT | `[1536,1280]` | raw patch 数不变 |
| merger | `[384,3584]` | `1536/2²` |
| fused sequence | `[1,480,3584]` | `96+384` 个位置 |
| each decoder layer | `[1,480,3584]` | residual 保持 shape |
| full logits | `[1,480,152064]` | 每位置一个词表分数向量 |
| final-position logits | `[1,152064]` | 供 next-token policy |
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
    HS -->|lm_head| LOG[logits 流<br/>480×152064]
    LOG -->|取最后位置| LAST[1×152064]
    LAST -->|argmax| ID[next token ID<br/>1]
    linkStyle 0,1,2 stroke-width:5px
    linkStyle 3 stroke-width:2px
    linkStyle 4 stroke-width:5px
    linkStyle 5,6 stroke-width:7px
    linkStyle 7,8 stroke-width:2px
```

**图 2-9　Sankey-style 张量流。** 线宽只帮助辨认“位置流量”收缩/汇合，不代表字节的精确比例；每条边上的 shape 才是可计算证据。

```mermaid
sequenceDiagram
    participant C as trace_qwen_vl.run_trace
    participant P as Qwen2_5_VLProcessor.apply_chat_template
    participant H as explicit forward hooks
    participant M as Qwen2_5_VLForConditionalGeneration.forward
    participant J as write_trace
    C->>P: image path + prompt
    P-->>C: processor tensors + image_grid_thw
    C->>H: register exact merger/layer names
    C->>M: native forward(use_cache=True)
    M->>H: merger output / layer inputs and outputs
    H-->>C: bounded TensorSnapshot records
    M-->>C: logits + past_key_values
    C->>C: last logits -> greedy argmax; run shape checks
    C->>H: finally remove every handle
    C->>J: sorted, indented JSON
```

**图 2-10　跨函数执行时序。** hook 生命周期包住且只包住 model forward；清理不依赖 forward 成功。

## 源码入口

- CLI：[labs/model_trace/trace_qwen_vl.py](../../labs/model_trace/trace_qwen_vl.py)
- Snapshot：[labs/model_trace/snapshot.py](../../labs/model_trace/snapshot.py)
- 单元测试：[tests/test_snapshot.py](../../tests/test_snapshot.py)
- 证据：[reference/source-registry.md](../../reference/source-registry.md)

## 实验

本地已执行的 `Syntax/Logic Checked` 项目：

```bash
cd multimodal-inference-infra
.venv/bin/python -m pytest tests/test_snapshot.py tests/test_shape_math.py -v
.venv/bin/python -m labs.model_trace.trace_qwen_vl --help
```

真实运行 `Hardware Required`：需要 PyTorch、Transformers `v5.9.0`、约 16 GB 权重及足够设备/主存；本仓库不自动下载。若运行失败，保留完整错误与软件版本，不把 Teaching Shape Record 写成 observation。

## 常见误区

- 把 hook trace 当无开销 profiler；CPU reduction 会同步设备。
- hook 使用“第一个包含 layer 的名字”；revision 漂移时可能静默错误，本工具只认显式名称。
- forward 抛错就跳过清理；`finally` 是不污染后续调用的必要条件。
- `Verified` 被理解为答案正确；它只说明该次执行和声明的结构检查通过。

## 参考资料

- [Transformers v5.9.0 Qwen2.5-VL 原生 forward](https://github.com/huggingface/transformers/blob/v5.9.0/src/transformers/models/qwen2_5_vl/modeling_qwen2_5_vl.py)
- [固定模型 revision](https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct/tree/cc594898137f460bfe9f0759e9844b3ce807cfb5)
- 访问与断言映射见[来源登记表](../../reference/source-registry.md)。
