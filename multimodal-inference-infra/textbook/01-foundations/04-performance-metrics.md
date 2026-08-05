# 性能度量：从时间戳到可比较结论

## 学习目标

- 用统一事件边界计算 TTFT、ITL、TPOT、E2E 与吞吐。
- 区分并发、执行批、利用率和 goodput。
- 识别请求加权、Token 加权、百分位与窗口选择造成的聚合错误。

## 为什么存在

同一个“30 ms/token”可能是单请求 TPOT、所有 Token 的全局平均 ITL，也可能是只测设备 kernel 的数值；它们不能直接比较。性能结论必须同时给出**单位、起止事件、样本集合、聚合方法和负载条件**。

## 输入

测量记录需要：同一测量面和单调时钟上的请求起点、每个输出 Token 事件，以及独立的协议终态 `t_done`；输入/输出 Token 数；成功、失败、取消、超时与质量状态；随时间变化的在途请求数；设备/缓存计数器；基准窗口起止与 offered load。服务端面使用“前端收到→前端事件”，客户端面使用“客户端发送→客户端事件”，两面不可交叉相减。

继续使用固定演算记录：`t0=0 ms`，`(t1,t2,t3,t4,t5)=(120,145,173,203,235) ms`，`N_out=5 token`。本例协议显式令 `t_done=t5=235 ms`，而非把该等式当成通用事实。

## 计算过程

### 指标字典

| 指标 | 定义与公式 | 单位、测量边界 | 常见聚合错误 | 可影响层 |
| --- | --- | --- | --- | --- |
| TTFT | 同一测量面 `t_first_token - t_start` | `ms/request`；服务端为前端收到→发出，客户端为发送→收到 | 跨客户端/服务端时钟相减；只报均值掩盖排队尾部 | 模型、引擎、后端、硬件、网络 |
| ITL | 同一测量面相邻输出 Token 事件之差 `t_i-t_(i-1)` | `ms/interval`；仅 `i≥2` | 把首 Token 前间隔纳入；先求每请求均值后声称是全局 Token 分布 | 引擎调度、Decode 后端/硬件、流式输出 |
| TPOT | 每请求相邻 Token 事件间隔均值 `(t_last-t_first)/(N_out-1)` | `ms/token`；`N_out≥2`，排除 TTFT；不是纯 Decode forward | 用 `E2E/N_out`；跨请求时把 Token 加权 ITL 与请求等权 TPOT混名 | 模型 Decode、引擎、后端、硬件、输出路径 |
| E2E latency | 同一测量面 `t_done-t_start` | `ms/request`；独立 done 事件，服务端/客户端分别报告 | 默认以最后 Token 代替 done；丢弃失败/零输出请求 | 全栈 |
| 请求吞吐 | 窗口内的成功完成事件数除以窗口时长 | `request/s`；外部固定事件窗口 | 用发出数代替完成数；窗口边界事件重复/漏计 | 引擎、全栈容量 |
| 输出吞吐 | 窗口内成功请求的输出 Token 发出事件数除以窗口时长 | `token/s`；与窗口同一测量面 | 把完整请求 Token 全塞入完成窗口；以 Decode 时长之和代替墙钟 | 模型、引擎、后端、硬件 |
| 并发（concurrency） | 某时刻尚未结束的在途请求数 `C(t)`；可报告时间均值 | `request` 或 `request·s/s`；明确是否含排队 | 把 `max_concurrency`、平均在途数和某步 batch size 当同一值 | 负载发生器、引擎调度/容量 |
| 利用率（utilization） | 指定资源在指定窗口的活跃/峰值比例；必须带计数器名 | `%` 或 `[0,1]`；设备、资源与采样窗口三者固定 | 用“GPU 利用率”替代 SM Active、DRAM 吞吐、KV 占用等向量；平均值掩盖空洞 | 后端映射、硬件、引擎供给 |
| Goodput | 与吞吐同一 `(w0,w1]` 完成窗口内，成功、质量通过且全部必需 SLO 指标已定义并合格的请求率 | `good request/s`；同一测量面/完成窗口、SLO 与严格 undefined 规则 | 换用 arrival/offered cohort；静默排除 TPOT 未定义请求；跨 SLO 比较 | 全栈与工作负载 |

vLLM 的生产指标把运行请求数、E2E、ITL、TTFT、Prefill/Decode 时间和 KV 使用率分别暴露，正说明“利用率/延迟”不是一个数。NVIDIA 的 serving benchmark 明确区分每请求 TPOT 与逐 Token ITL：单请求时二者数值相等，跨请求聚合权重可能不同。

### 固定请求的复算

```text
TTFT = 120 ms
ITLs = [25, 28, 30, 32] ms
TPOT = (235 - 120) ms / (5 - 1) token
     = 28.75 ms/token
E2E  = t_done - t0 = 235 ms - 0 ms
     = 235 ms/request
```

这里 `E2E=TTFT+4×TPOT` 只因本例协议规定 `t_done=t5`。若 final chunk/finish reason 晚于 `t5`，差值还要加入尾部完成时间；若请求零输出或失败，TTFT/ITL/TPOT 可未定义，但 `t_done-t0` 仍给出对应终态的 E2E，并必须按终态分组报告。

本书默认**事件窗口**：只数时间戳位于开闭区间 `(w0,w1]` 的成功请求完成事件和输出 Token 发出事件；失败/取消请求已发出的部分 Token 排除并单独报告。若本例外部窗口为 `(0,235 ms]`，只含这一条成功请求的 5 个 Token 事件，窗口长度仍为 `235 ms`：

```text
output_throughput = 5 token / 0.235 s
                  = 21.2766 token/s
request_throughput = 1 request / 0.235 s
                   = 4.2553 request/s
```

`21.2766 token/s` 包含首 Token 前等待；Decode-only 的间隔速率是 `4 token/0.115 s=34.7826 token/s`，它回答不同问题，不能也命名为同一窗口的 output throughput。

### 聚合规则

设请求 `r` 有 `N_r` 个输出 Token，TPOT 合格集合为 `E={r | N_r≥2}`。请求等权的平均 TPOT 是 `Σ_(r∈E) TPOT_r / |E|`，`E` 为空时未定义；全体相邻 Token 等权的 ITL 是 `Σ_(r∈E)Σ_i ITL_(r,i) / Σ_(r∈E)(N_r-1)`。长输出在后者权重更大。

百分位必须从目标粒度的原始样本计算：TTFT P99 用每请求 TTFT，ITL P99 用每个相邻 Token 间隔。不能对每分钟 P99 再取平均并称整场 P99。报告吞吐/延迟组合时，还要同时给出输入长度、输出长度分布、到达过程、并发/请求率和失败规则。

Goodput 与吞吐共用同一完成事件窗口。令 `R_done(W)={r | t_done(r)∈(w0,w1]}`：窗口前已在途但本窗完成的请求计入；本窗到达但以后完成的请求留给后续窗口。滚动窗口不 drain 回当前窗口；停止发压后的终态进入单独 drain 窗口。对 `R_done` 中每个请求，成功、质量和每个必需 SLO 指标都要通过；任一必需指标未定义则严格判为非 good 并单列 undefined 计数。

例如约束 `TTFT≤150 ms`、`TPOT≤30 ms/token` 时，本例在 `(0,235 ms]` 内 done，`TTFT=120 ms`、`TPOT=28.75 ms/token` 均合格；若 `R_done` 仅此请求，则 goodput 为 `1/0.235=4.2553 good request/s`。换成 `TPOT≤25 ms/token`，总吞吐不变而 goodput 为 `0`。若另一请求只输出 1 Token，TPOT 未定义：在含 TPOT SLO 时它不算 good，记录 `undefined_slo_count{TPOT}+=1`，而不是从 `R_done` 删除。

## 输出

一条可比较的结果应输出：工作负载与版本、计时边界、样本数和持续时间、错误/质量规则、TTFT/ITL/TPOT/E2E 的均值与指定百分位、请求/输出吞吐、并发分布、命名后的资源利用率，以及带 SLO 的 goodput。完整字段见[指标规范](../../reference/metrics.md)，公式见[公式表](../../reference/formulas.md)。

## 图解

```mermaid
flowchart LR
    A[t0=0<br/>server frontend arrival]
    B[t1=120<br/>server emits token 1]
    C[t2=145<br/>server emits token 2]
    D[t3=173<br/>server emits token 3]
    E[t4=203<br/>server emits token 4]
    F[t5=t_done=235 ms<br/>server emits token 5<br/>本例同时 done]
    A -->|TTFT 120 ms| B
    B -->|ITL 25 ms| C
    C -->|ITL 28 ms| D
    D -->|ITL 30 ms| E
    E -->|ITL 32 ms| F
    A -.->|E2E 235 ms| F
    B -.->|TPOT: 4 个 ITL 的均值| F
    A ==>|benchmark wall window 0.235 s| F
```

**图 1-4　服务端指标测量时间线。** 所有事件来自服务器同一单调时钟。先沿实线读取五个 emit：第一条边是 server TTFT，之后四条边是 server ITL；`t1→t5` 的虚线表示 TPOT 区间。`t0→t_done` 才是 E2E；图中仅因教学协议令 `t_done=t5` 才与最后 Token latency 重合。最下方是服务端事件窗口，吞吐只计落入窗口的事件。

## 源码入口

- 固定请求与最大输出长度：[labs/common/canonical_request.py](../../labs/common/canonical_request.py)
- 数值 helper：[labs/common/shape_math.py](../../labs/common/shape_math.py)
- 指标登记模板：[reference/metrics.md](../../reference/metrics.md)
- 统一公式：[reference/formulas.md](../../reference/formulas.md)

## 实验

状态：`Syntax/Logic Checked`。用无第三方依赖的短脚本复算时间指标：

```bash
cd multimodal-inference-infra
.venv/bin/python - <<'PY'
t = [0, 120, 145, 173, 203, 235]
t_done = 235  # 本例协议规定 done 与 t5 重合
itls = [b - a for a, b in zip(t[1:-1], t[2:])]
print(itls, sum(itls) / len(itls), t_done - t[0], 5 / 0.235)
PY
```

预期输出包含 `[25, 28, 30, 32] 28.75 235 21.276595...`。

## 常见误区

- **平均延迟足以描述服务。** 交互体验与 SLO 常由尾部决定，必须保留请求级样本。
- **TPOT 和 ITL 永远可互换。** 仅单请求内的平均相等；跨请求时一个请求等权、一个 Token 间隔等权。
- **E2E 必然在最后 Token 结束。** E2E 使用独立协议终态 `t_done`；只有本例这样的协议才令它与 `t5` 重合。
- **吞吐越高 goodput 越高。** 超过容量后，完成总量可能增加但更多请求违反 TTFT/TPOT SLO。
- **Goodput 可以挑掉不适用请求。** 本书用完成事件窗口的完整 `R_done`；含 TPOT SLO 时单 Token 请求因 TPOT 未定义而严格不算 good，并必须单列。
- **高 SM Active 证明算力瓶颈。** 还需 DRAM、Tensor Active、内核和空洞等证据；一个 warp 活跃也可能让时间活跃指标非零。

## 参考资料

- [TensorRT-LLM 1.2.0 Serving Benchmark Metrics](https://nvidia.github.io/TensorRT-LLM/1.2.0/commands/trtllm-serve/run-benchmark-with-trtllm-serve.html)：TTFT、TPOT、ITL、E2E 与吞吐定义。
- [vLLM v0.18.0 Production Metrics](https://docs.vllm.ai/en/v0.18.0/usage/metrics/)：请求、缓存与分阶段服务指标。
- [MLPerf Inference Rules](https://github.com/mlcommons/inference_policies/blob/master/inference_rules.adoc)：测量系统、场景、延迟约束、质量与吞吐边界。
- [NVIDIA Nsight Deep Learning Designer GPU Metrics](https://docs.nvidia.com/nsight-dl-designer/UserGuide/index.html#gpu-metrics-tensorrt-only)：SM、DRAM、PCIe 与 Tensor Active 的不同含义。
- 本书核验记录见[来源登记表](../../reference/source-registry.md)。
