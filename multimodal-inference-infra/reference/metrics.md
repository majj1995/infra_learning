# 推理性能指标采集规范

本页定义采集与聚合契约，状态为 `Syntax/Logic Checked`；模板中的“待填写”不是测量值。只有在记录具体环境、工作负载和原始事件后，某次报告才可标为 `Verified`，当前 CUDA/Ascend 性能仍为 `Hardware Required`。

## 最小实验身份

每份结果先记录：

- 时间、地点、操作者与验证状态（`Verified`、`Syntax/Logic Checked`、`Hardware Required`）；
- 模型、处理器、权重 revision、dtype、量化与生成参数；
- 引擎/后端/驱动版本、硬件型号数量与拓扑；
- 输入/输出长度分布、媒体数量和形状、数据集/固定请求标识；
- 到达过程、offered request rate 或 max concurrency、持续时间、预热和随机种子；
- 计时位置与单调时钟、流式协议、成功/超时/取消、非空 `quality_rule_id` 与三态质量规则。

缺少这些字段的指标只能用于本次诊断线索，不能作为跨版本结论。

## 必需事件日志

每请求至少保存：`request_id`、服务端 `server_arrival_time/server_emit_times/server_done_time`，或客户端 `client_send_time/client_receive_times/client_done_time`；另存 `scheduled_time`（若可得）、输入/输出 Token 数、终态（成功、失败、取消、超时）、错误类型、`quality_pass=true/false/null` 和 `quality_rule_id`。`null` 表示未评估，不是通过。`*_done_time` 是协议显式的终态事件，不能从最后 Token 时间暗推；同一指标只用一个测量面的单调时间戳，服务端与客户端事件禁止同名覆盖或交叉相减。

## 指标定义与报告规则

| 指标 | 原始样本 | 默认报告 | 必须注明 | 禁止做法 |
| --- | --- | --- | --- | --- |
| TTFT | 每个 `N_out≥1` 终态请求同一面的 `t1-t0` | 按终态分组的 count、mean、P50/P90/P99、max，ms | server 收到→发出，或 client 发送→收到 | 跨面相减；零输出记 0；只报 Prefill kernel 时间却命名 TTFT |
| ITL | 同一面每个 `N_out≥2` 终态请求从第二个 Token 起的 emit/receive 间隔 | 按终态分组的 interval count、mean、P50/P90/P99、max，ms | server emit 或 client receive；是否含缓冲 | 把 TTFT 当第一个 ITL；先按请求平均再算 Token P99 |
| TPOT | 每个 `N_out≥2` 终态请求的相邻 Token 事件间隔均值 | 按终态分组的 eligible count、mean、P50/P90/P99，ms/token | 单 Token/零输出数量与未定义处理 | `E2E/N_out`；把它当纯 Decode forward；单 Token记 0 |
| E2E | 每个有终态请求的 `t_done-t0` | 按成功/失败/取消/超时分组，count、mean 与尾百分位，ms | done 协议（final chunk、finish reason、错误/取消确认等） | 用最后 Token 替代 done；丢弃零输出或失败样本 |
| 请求吞吐 | 开闭事件窗口 `(w0,w1]` 内的成功完成事件 | request/s 与计数 | 测量面、预热、窗口边界在途规则 | 用发出数作完成数；边界事件重复计数 |
| 输出吞吐 | 同一事件窗口内、成功请求的 Token 发出事件 | token/s 与事件数 | 测量面、EOS/隐藏 Token、失败部分输出 | 把完整请求全计入完成窗口；平均每请求速率冒充系统吞吐 |
| 并发 | 请求到达/完成事件构造的 `C(t)` | max、时间均值、时间加权 P50/P99，request | 是否包含队列；按各恒定区间持续时间加权 | 只报配置的 max concurrency；对事件采样点直接求百分位 |
| 利用率 | 工具原始计数器时间序列 | mean、P50/P99/max，带 `%`/ratio | 工具、计数器、设备、采样周期 | 仅写“GPU 利用率”；跨资源求一个平均 |
| Goodput | `(w0,w1]` 内 `t_done` 的全部终态请求逐个判定 | good request/s、good/`R_done`、质量 defined/pass/fail/undefined、各终态、各指标 undefined counts | 与吞吐相同测量面/窗口、`quality_rule_id`、完整 SLO、offered load、严格 undefined 失败规则 | 把 `quality_pass=null` 当通过；改用 arrival cohort；静默排除 TPOT 未定义的单 Token 请求；把总吞吐改名 goodput |

## 聚合顺序

1. 先保留请求级和 Token 间隔级原始样本；
2. 按预先声明的成功/质量规则标注，而不是删除坏样本；
3. 按正确粒度计算每请求 TTFT/TPOT/E2E 与每间隔 ITL；
4. 在整场目标样本上一次性算延迟百分位；并发百分位按 `C(t)` 的持续时间加权；
5. 用开闭完成事件窗口计算系统吞吐，并单列失败请求的部分输出；窗口前在途但本窗 done 的请求计入，本窗到达但以后 done 的请求留给后窗；
6. 在同一 `R_done` 上按预先声明的 SLO 计算 goodput；必需指标未定义时严格判为非 good 并累计 `undefined_slo_count`；
7. 停止发压后的完成事件进入单独 drain 窗口，不回填先前窗口。

请求等权 TPOT 与 Token 间隔等权 ITL 需要分别报告。分布变化时，`mean(TPOT_r)` 不等于 `mean(all ITL)`。

## 最小结果表模板

| 字段 | 值 |
| --- | --- |
| 状态 | `Hardware Required` |
| 请求/工作负载 | 待填写 |
| 版本与硬件 | 待填写 |
| 到达过程 / offered load | 待填写 |
| 窗口 / 预热 | 待填写 |
| 成功 / 失败 / 质量通过 | 待填写 |
| 输入 / 输出 Token 分布 | 待填写 |
| TTFT mean/P50/P99 | 待填写 ms |
| TPOT mean/P50/P99 | 待填写 ms/token |
| ITL mean/P50/P99 | 待填写 ms |
| E2E mean/P50/P99 | 待填写 ms |
| 请求 / 输出吞吐 | 待填写 request/s；token/s |
| 并发 mean/max | 待填写 request |
| 资源计数器 | 待填写工具、名称、mean/P99/max |
| SLO / goodput | 待填写约束、undefined counts、`R_done`/good；good request/s |

公式见[多模态推理公式表](formulas.md)，术语见[术语表](glossary.md)，官方口径见[来源登记表](source-registry.md)。

## 从指标进入排障

| 首要异常 | 先确认的口径 | 下一入口 |
| --- | --- | --- |
| TTFT | 起点/首 emit 同一测量面，拆 queue、processor、Prefill、首 token postprocess | [TTFT 案例](../cases/ttft-high.md)与[事故 Runbook](../textbook/07-performance-and-troubleshooting/05-incident-runbook.md) |
| TPOT/ITL | 请求等权 TPOT 与 interval 等权 ITL 分开，保留 scheduler wait 与 stream buffering | [TPOT 案例](../cases/tpot-high.md) |
| OOM/KV | 失败时点、权重/KV/activation/workspace 分阶段账本，reserved 与 live 分开 | [KV/OOM 案例](../cases/kv-oom.md) |
| GPU/NPU 结果差异 | 相同 revision、tokenized input、采样规则与质量规则，再比较首个不同张量边界 | [GPU/NPU 差异案例](../cases/gpu-npu-divergence.md) |
| 吞吐下降但延迟不变 | offered load、完成窗口、错误/取消、并发时间积分与 Goodput 分母 | [Benchmark 方法](../textbook/07-performance-and-troubleshooting/01-benchmark-methodology.md) |

定位时先保留本页定义的原始事件，再进入后端 profiler；汇总表不能替代 request timeline。
