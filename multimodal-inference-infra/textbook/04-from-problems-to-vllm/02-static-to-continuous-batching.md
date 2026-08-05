# 从静态 Batch 到 Continuous Batching

## 学习目标

- 用同一 workload 直接比较“固定 cohort”与“每 iteration 可接纳”。
- 区分请求 admission、token scheduling 与 model execution。
- 解释 continuous batching 改善等待的条件、代价与失效边界。

## 为什么存在

[原生生成基线](../03-native-generation/05-prefill-decode-and-batching.md)的静态 batch 在开始前确定成员，执行中到达的请求只能等整个 cohort 结束。长请求仍在 Decode 时，设备可能每步只处理很少 token，但短请求不能填入空位。问题不是 Transformer forward 算错，而是 batch 生命周期和请求生命周期被绑在一起。

## 调用入口

`simulate_static_batch(requests,token_budget)` 在 active cohort 清空前不接纳新请求；`simulate_continuous_batch` 每个 step 接纳所有已到请求。两者共享验证、预算与事件格式，差异只在 admission，便于做因果对照。

## 关键对象

- `pending`：尚未获准进入 active set 的请求，按 `(arrival_step,input_order)` 排序。
- `active`：本 step 可竞争预算的未完成请求。
- remaining prompt/output：决定本 step 是 Prefill 还是 Decode。
- `TimelineEvent`：只记录实际获得的正 token 数，完成请求不产生占位事件。

### 问题到机制案例

| 推导项 | 本案例 |
| --- | --- |
| Baseline path | 原生 `generate_cached` 的 batch 成员从调用开始到同步退出保持固定。 |
| Workload | `long=(arrival 0,prompt 8,business output 4)`；`short=(1,1,1)`；model-input budget `2`。 |
| Metric | short 的 first-scheduled/done step、long 是否仍 active、每 step token 总量；真实实验映射 TTFT/E2E。 |
| Root cause | cohort completion 是唯一 admission 边界，后到短请求看不到运行中 batch 的空闲槽位。 |
| vLLM design objective | 在 model iteration 粒度重新形成调度决策，让完成请求退出、已到请求进入，同时守住 token/sequence/KV 约束。 |
| Data structure | waiting/running 状态与 per-request token progress；v0.18.0 scheduler interface 每 step 返回 request-token 字典。 |
| Algorithm | static：仅 active 为空时 admit；continuous：每 step admit。Prefill 处理 prompt 并采样首输出；只有后续 `N_out-1` 个输出各需要把上一个已采样 token 作为 Decode input。每个 Decode 每 step 至多 1 input token，剩余 budget 分给 Prefill。 |
| Trade-off | 更低排队等待换来更频繁的 batch 重排、元数据更新、输入准备与动态执行形状。 |
| Failure boundary | 高负载下 continuous 仍会排队；错误优先级可令长/短请求饥饿；本 lab 没有抢占和 KV 容量。 |
| GPU/NPU consideration | GPU CUDA Graph 与 NPU 图编译都可能偏好稳定 shape；动态 batch 收益必须连同重编译、padding、同步和算子支持实测。 |
| Comparison experiment | 固定 workload 下 static 的 long 在 step 6 完成、short 在 step 7 Prefill 并产生唯一输出；continuous 的 short 在 step 1 加入并在该 Prefill 结束时完成。这里只比较逻辑 scheduling step，不是毫秒。 |

## 执行时序

每个 step 先 admission，再以 step 开始时的 phase 调度。Prefill forward 的末位置 logits 已采样 `y1`；只有请求还需 `y2` 时，下一 step 才把尚未写入 KV 的 `y1` 作为 Decode model input。一次 Decode forward 写入 `y_i` 的 KV 并采样 `y_{i+1}`。最终业务 token 已采样/emit 后请求完成，它不会为“写回自己”再触发一次 forward。Decode 的自回归依赖令每请求每 step 最多取 1 model-input token；Prefill 可以处理多个 prompt tokens。该规则用于解释压力，不是 vLLM v0.18.0 算法副本。

## 状态变化

| 模式 | step 0 | step 1 | step 2 | short 首次/完成 |
| --- | --- | --- | --- | --- |
| static | long P×2 | long P×2 | long P×2 | step 7 / 7 |
| continuous | long P×2 | long P×1 + short P×1，short 产出并完成 | long P×2 | step 1 / 1 |

两条路径最终都执行 long `8P+3D-input`、short `1P+0D-input`，并分别产生 4/1 个业务输出。最后一个输出只被采样，不再作为 model input；所以差异不是少做业务输出，而是 admission 时点。

## 输出与观测

测试逐 step 求和以验证 `≤token_budget`，逐请求/phase 求和以验证 model-input work 守恒：合法的有输出请求必须 `prompt_tokens>0`，其 `P=prompt_tokens,D=max(output_tokens-1,0)`；无输出时两者为 0。`output=1` 用例锁定“Prefill 产生首输出、无 Decode input”，非法的零 prompt/正输出用例则锁定“没有 model input 就没有 logits 来源”。真实 serving 还需 arrival/emit/done 单调时间戳，不能从 timeline 推断 TTFT、ITL 或 GPU 利用率。

## 图解

```mermaid
sequenceDiagram
    participant L as long arrival 0
    participant S as scheduler
    participant Q as short arrival 1
    rect rgb(255,240,235)
        Note over L,S: Static cohort
        L->>S: step 0 enter
        Q-->>S: step 1 wait
        S->>S: step 0..6 only long model inputs
        S-->>Q: step 7 admit short; Prefill yields only output
    end
    rect rgb(235,250,240)
        Note over L,S: Continuous admission
        L->>S: step 0 prefill 2
        Q->>S: step 1 prefill 1
        S-->>Q: Prefill samples first and only output; finish step 1
        S->>L: long remains active
    end
    link S: simulator @ ../../labs/scheduling_simulator/simulator.py#simulate_continuous_batch
```

图的关键比较是 short 是否能在 long 完成前进入，不是两种模式的绝对步数。

## 源码入口

- 两种 admission：[simulator.py](../../labs/scheduling_simulator/simulator.py)
- 可观察契约：[test_scheduler_simulator.py](../../tests/test_scheduler_simulator.py)

## 实验

状态：`Syntax/Logic Checked`。运行 `test_continuous_batch_admits_a_short_request_while_long_request_is_active`、`test_one_output_token_is_produced_by_prefill_without_a_decode_input` 与 `test_every_required_model_input_executes_exactly_once`；再交换到达顺序、budget 和 prompt/output 比例，确认结论依赖 workload。GPU/NPU 的 TTFT/E2E 对照为 `Hardware Required`。

## 常见误区

- continuous batching 等于“无限并发”；它仍受 token、sequence、KV 和硬件容量限制。
- 新请求可以在 kernel 执行中途插入；admission 发生在 iteration 边界。
- short 提前完成说明吞吐一定提高；延迟、吞吐和调度开销需分别测量。
- simulator 的 Decode-first 是当前 vLLM 策略；它只是受测教学规则。
- `output_tokens=1` 还要一次 Decode 才完成；首输出已由 Prefill logits 产生。

## 参考资料

- vLLM v0.18.0 迭代级 scheduler interface 与统一 token budget 证据见[来源登记表](../../reference/source-registry.md)。
- 服务时间指标定义见[指标规范](../../reference/metrics.md)。
