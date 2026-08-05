# 从单条生成到服务目标：先定义可测问题

## 学习目标

- 把[原生生成基线](../03-native-generation/05-prefill-decode-and-batching.md)的单机 generation loop 转写成到达、排队、执行、完成四类服务事件。
- 复用既有 TTFT、ITL、TPOT、E2E、吞吐与 goodput 定义，不用“更快”替代指标。
- 说明本篇为何只推导设计目标，不替代下一篇的完整 vLLM 架构。

## 为什么存在

`generate_cached` 能证明一次请求如何 Prefill、逐 token Decode 和更新 KV Cache，却没有 arrival queue、跨请求 admission、全局 token budget 或资源回收。因此“模型能生成”不等于“服务能在给定 offered load 下稳定完成”。进入 vLLM 之前，第一步不是背组件名，而是构造一个会失败且能复现的服务问题。

本篇当前 vLLM 事实统一钉在官方 `v0.18.0` release commit `bcf2be9`，访问日期 `2026-08-05`；具体证据登记在[来源登记表](../../reference/source-registry.md)。模拟器自己的规则是可审计教育模型，**不声称复刻 vLLM v0.18.0 或任何其他版本**。

## 输入

工作负载用 `RequestSpec(request_id,arrival_step,prompt_tokens,output_tokens)` 表示。`arrival_step` 是离散到达边界，`output_tokens` 是业务输出长度。教学模型不凭空补 BOS：`output_tokens>0` 时必须有 `prompt_tokens>0`，Prefill model input 是全部 prompt tokens，并从末位置 logits 采样首个业务输出；之后仅有 `max(output_tokens-1,0)` 个已采样 token 需要作为 Decode model input。`token_budget` 约束 timeline 中的 model-input tokens，不是每请求配额，也不把采样输出再计一次。真实压测仍必须按[指标规范](../../reference/metrics.md)补齐时间、模型、版本、硬件、到达过程、终态和质量规则；step 不能冒充毫秒。

## 计算过程

### 案例：串行 loop 在并发到达下没有服务契约

| 推导项 | 本案例 |
| --- | --- |
| Baseline path | `labs/native_generation/generate.py::generate_cached` 从函数调用开始，直到整批同步完成才返回；没有 arrival/admission 事件。 |
| Workload | `long=(0,8,4)` 表示 8 prompt/4 business output，`short=(1,1,1)` 表示 1 prompt/1 business output，全局 model-input `token_budget=2`。 |
| Metric | 先观测每请求 first-scheduled step、done step、每 step token 总数；真实服务再映射到 TTFT/E2E/吞吐，定义完全复用指标规范。 |
| Root cause | generation policy 只管理一批 tensor 的 token 状态，不拥有跨请求队列、预算和完成回收。 |
| vLLM design objective | 在迭代边界根据已到请求和有限资源产生可执行 batch，并把调度与 model forward 解耦。 |
| Data structure | 教学版使用 `RequestSpec`、每请求 remaining tokens 与 `TimelineEvent`；vLLM v0.18.0 的官方 scheduler interface 产出 `{request_id:num_tokens}` 风格的每步决策。 |
| Algorithm | 每 step：接纳已到请求→在全局预算内分配 token→记录 phase→删除完成请求；具体策略留给后续问题逐项约束。 |
| Trade-off | 更频繁地重组 batch 可降低等待，却增加调度、输入准备和动态 shape 成本。 |
| Failure boundary | timeline 不执行模型、KV 分配、抢占、采样、流式发送或时钟计量，不能预测真实延迟与吞吐。 |
| GPU/NPU consideration | 相同 admission 目标下，kernel launch、图捕获/编译和 host-device 同步成本不同，最优迭代粒度不能跨 GPU/NPU 直接搬运。 |
| Comparison experiment | 对同一 JSON 工作负载分别运行 static/continuous，先检查预算、arrival 与 model-input work 守恒：每个有输出请求为 `prompt_tokens + output_tokens - 1`，零输出为 0；再在真实后端按同一指标身份比较 TTFT/E2E/goodput。 |

## 输出

纯模拟器输出 `TimelineEvent(step,request_id,phase,scheduled_tokens)` JSON。它能回答“谁在第几步处理多少 model-input token”，不能回答“采样/emit 了几个 token”或“这一 token 花了多少毫秒”。逻辑层先满足不提前、不超预算、不丢/重 model-input work、完成即移除；业务首输出是 Prefill 的结果，最终输出已采样但不再回填 KV。硬件层再以统一指标和真实事件时钟验收性能。

## 图解

```mermaid
flowchart LR
    B[原生 cached loop] --> W[加入 arrival workload]
    W --> O[观测 queue 与 token budget]
    O --> Q{哪条不变量失败}
    Q -->|新请求等整批| C[需要迭代级 admission]
    Q -->|KV 预留浪费| P[需要块式管理]
    Q -->|Prefill 阻塞| H[需要预算化 Prefill]
    Q -->|重复输入重算| R[需要安全复用]
    Q -->|单卡放不下| D[需要分布式边界]
    C --> V[下一篇验证完整 vLLM 架构]
    P --> V
    H --> V
    R --> V
    D --> V
    click B "../../labs/native_generation/generate.py#generate_cached" "查看朴素 cached loop"
    click W "../../labs/scheduling_simulator/simulator.py#RequestSpec" "查看工作负载"
    click O "../../labs/scheduling_simulator/simulator.py#TimelineEvent" "查看 timeline"
```

图中每条箭头从观测问题出发；它不是 vLLM 组件清单，也不表示这些机制只能按图中顺序实现。

## 源码入口

- 纯调度模型：[simulator.py](../../labs/scheduling_simulator/simulator.py)
- 不变量测试：[test_scheduler_simulator.py](../../tests/test_scheduler_simulator.py)
- 原生生成基线：[generate.py](../../labs/native_generation/generate.py)
- 指标口径：[metrics.md](../../reference/metrics.md)

## 实验

状态：`Syntax/Logic Checked`。先运行 `.venv/bin/python -m pytest tests/test_scheduler_simulator.py -v`，再把同一请求数组输入两个 simulator。`output_tokens=1` 的请求只能出现 Prefill event，不能额外出现 Decode；`prompt_tokens=0,output_tokens>0` 必须被拒绝，避免声称无 logits 来源也能产生首输出。逻辑实验只比较 step 和 model-input work。任何 GPU/NPU 延迟、吞吐或利用率结论均为 `Hardware Required`。

## 常见误区

- 把 simulator step 写成 TTFT 毫秒；它没有真实时钟。
- 把 `token_budget` 当每请求配额；它是同一 iteration 的全局上限。
- 从功能名反推问题；本篇要求先展示 baseline path、workload 和 metric。
- 把本篇当 vLLM 源码导读；完整对象关系、进程和请求生命周期属于下一篇。

## 参考资料

- 当前版本的 scheduler interface、release commit 与指标依据见[来源登记表](../../reference/source-registry.md)。
- 统一服务指标与实验身份见[指标规范](../../reference/metrics.md)。
