# Naïve 自回归 Loop：把每一行状态变化摊开

## 学习目标

- 逐行解释 model input、logits slice、greedy、token/mask append 和 EOS 检查。
- 画出全序列重算怎样随输出长度扩张。
- 用 `GenerationStep` 审计每个选择发生的位置。

## 为什么存在

naïve loop 很慢，却是最透明的正确性基线：第 `i` 步把长度 `N_in+i-1` 的完整序列重新 forward，不复用历史 KV。它让读者先看清状态机，再理解 cache 优化究竟删掉了哪部分重复工作。

## 调用入口

`generate_naive(model,input_ids,attention_mask,max_new_tokens,eos_token_id)` 接收 `[B,S]` token/mask。它固定使用 greedy；若要讲 sampling，单独调用 [sample_token](../../labs/native_generation/sampling.py) 而不要把随机策略混入这条对照基线。

## 关键对象

- `sequence`：已包含 prompt 和所有已接受输出 token，shape 每步从 `[B,S+i]` 变为 `[B,S+i+1]`。
- `mask`：始终与 `sequence` 同 shape；输入只允许全 `1` 或左侧 `0` 后接连续 `1`，每个新 token 再追加一个 `1`。
- `cache_position`：因为每步从头重算，值为 `0..current_length-1`。
- `next_logits`：只取 model output 的最后位置，shape `[B,V]`。
- `GenerationStep`：记录选择出的第一行 token、追加位置、logits shape、`cache_length=0` 与局部耗时。

## 执行时序

1. 校验 `[B,S]` 且 token/mask shape 相同；拒绝右 padding/非连续 mask；预算 `0` 直接返回。
2. 在每轮开始令 `position=current_sequence_length`，重建从 `0` 起的完整位置。
3. `use_cache=False` 调 model，输入长度为 `S+i`。
4. 取 `outputs.logits[:,-1,:]`，逐 batch row 做 argmax。
5. 先 append token，再 append mask；记录 step。
6. append 后检查 batch 所有 row 是否都是 EOS；是则保留 EOS 并停止，否则下一轮重送增长后的完整序列。

## 状态变化

固定 `S=480`、输出 `y1..y5` 时，forward 输入长度依次为 `480,481,482,483,484`，总共处理 `2410` 个 token-position；最后 `y5` 被选中并追加，但不会再触发长度 `485` 的 forward。第 `i` 个 step 的 `position=480+i-1`，cache 始终为 `0`。

## 输出与观测

返回序列最终 shape 为 `[B,480+N]`；`N` 由首次满足 EOS 或预算决定。测试直接记录 fake model 每次收到的 input/mask/position，而不是只断言最终字符串，因此漏掉任一更新都会失败。

## 图解

```mermaid
flowchart TD
    V[校验 input/mask/budget] --> P[position = sequence.shape 1]
    P --> C[cache_position = 0..position-1]
    C --> F[model full forward<br/>use_cache=False]
    F --> L[next_logits = logits 最后位置]
    L --> G[greedy_token 得到 B 个 ID]
    G --> T[sequence append token column]
    T --> M[attention_mask append ones]
    M --> R[记录 GenerationStep<br/>cache_length=0]
    R --> E{所有 row 都是 EOS?}
    E -->|否且预算未尽| P
    E -->|是或预算尽| O[返回 sequence + steps]
    click V "../../labs/native_generation/generate.py#_validate_generation_inputs" "查看输入校验"
    click P "../../labs/native_generation/generate.py#generate_naive" "查看 naïve loop"
    click C "../../labs/native_generation/generate.py#_new_positions" "查看位置构造"
    click F "../../labs/native_generation/generate.py#generate_naive" "查看 full forward"
    click G "../../labs/native_generation/sampling.py#greedy_token" "查看 greedy"
    click T "../../labs/native_generation/generate.py#_concat_columns" "查看 token append"
    click M "../../labs/native_generation/generate.py#_append_attention" "查看 mask append"
    click E "../../labs/native_generation/generate.py#_all_tokens_equal" "查看 EOS"
```

```mermaid
flowchart LR
    S0[step 0 forward<br/>x1...x480] --> Y1[select y1]
    S1[step 1 forward<br/>x1...x480 y1] --> Y2[select y2]
    S2[step 2 forward<br/>x1...x480 y1 y2] --> Y3[select y3]
    S3[step 3 forward<br/>... y1 y2 y3] --> Y4[select y4]
    S4[step 4 forward<br/>... y1 y2 y3 y4] --> Y5[select y5 / EOS]
    Y1 --> S1
    Y2 --> S2
    Y3 --> S3
    Y4 --> S4
    click S0 "../../labs/native_generation/generate.py#generate_naive" "完整序列重算"
    click S1 "../../labs/native_generation/generate.py#generate_naive" "完整序列重算"
    click S2 "../../labs/native_generation/generate.py#generate_naive" "完整序列重算"
    click S3 "../../labs/native_generation/generate.py#generate_naive" "完整序列重算"
    click S4 "../../labs/native_generation/generate.py#generate_naive" "完整序列重算"
```

第一张图逐行对应函数；第二张图显示重复计算扩张，每个 forward 节点都链接到 `generate_naive`。

## 源码入口

- 实现：[generate.py](../../labs/native_generation/generate.py) 的 `generate_naive`
- 确定性 fake causal model：[test_generation.py](../../tests/test_generation.py)

## 实验

状态：`Syntax/Logic Checked`。运行 `.venv/bin/python -m pytest tests/test_generation.py::test_naive_loop_recomputes_full_sequence_and_updates_mask_each_step -v`，观察期望的输入长度 `3,4,5`、mask 长度 `3,4,5` 和位置范围。

## 常见误区

- 先检查 EOS 再 append，导致输出丢失 EOS。
- token 增长但 mask 不增长，下一步 shape 或语义错误。
- 使用右 padding后仍取最后一列 logits；最后一列是 pad，不是最后一个有效 prompt token。
- 认为 `use_cache=False` 就不重复 attention；实际上整段 decoder 仍重跑。
- 把完整 logits `[B,S,V]` 都拿来选 token；决策只需要末位置 `[B,V]`。

## 参考资料

- 固定 `N_in=480` 见[张量形状基线](../../reference/tensor-shapes.md)。
- 官方 generation/cache 依据见[来源登记表](../../reference/source-registry.md)。
