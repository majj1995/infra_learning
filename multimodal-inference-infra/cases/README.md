# Incident 案例索引

这些案例是 tabletop 与目标硬件复演模板，不是已发生事故或硬件测量。统一指标口径见[指标规范](../reference/metrics.md)，处置流程见[Incident Runbook](../textbook/07-performance-and-troubleshooting/05-incident-runbook.md)，环境能力先查[兼容矩阵](../reference/compatibility-matrix.md)。所有设备观察默认状态为 **Hardware Required**。

| 案例 | 主症状 | 必须覆盖的变量 | 入口 |
| --- | --- | --- | --- |
| TTFT 高 | 首 Token 尾延迟退化 | 图片数/分辨率、processor/视觉 Token、长上下文、Prefill、dtype/operator fallback | [ttft-high.md](ttft-high.md) |
| TPOT 高 | 首 Token 后流式间隔退化 | Prefill/Decode 干扰、scheduler gap、通信不均、Decode compute/memory | [tpot-high.md](tpot-high.md) |
| KV OOM | admission/profile/稳态分配失败 | 长上下文、并发、多图视觉位置、KV/allocator/workspace/graph | [kv-oom.md](kv-oom.md) |
| GPU/NPU 分歧 | 质量、错误或阶段性能不一致 | processor/权重、unsupported operator/dtype、collective、数值精度 | [gpu-npu-divergence.md](gpu-npu-divergence.md) |

## 复演规则

1. 固定 model/processor revision、匿名 request ids、workload metadata 与 `(w0,w1]`；
2. 先运行无 profiler 基线，再按案例的 minimum evidence 开短采集窗口；
3. 每次只执行一个 falsification test，记录预期和否证结果；
4. GPU/NPU 分别保存 trace，不把 kernel/operator 名、graph 能力或峰值数字跨设备复制；
5. corrective 后恢复完整 workload、质量与容量回归；
6. 未取得目标设备 evidence 时保持 **Hardware Required**，不得把假设升级成结论。
