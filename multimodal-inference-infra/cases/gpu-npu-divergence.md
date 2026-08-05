# Case：GPU 与 NPU 输出、错误或阶段性能分歧

状态：**Hardware Required**。这是结构化复演模板，不声称两后端等价或给出实测差异。

## Symptom

同一业务请求在 GPU 和 NPU 上出现以下至少一项：任务质量超过预定容差、finish reason/输出长度不同、某端 unsupported operator/dtype/graph error、只在多卡出现 hang/错误，或阶段性能排序显著不同。随机 sampling 的文本差异不能在未固定随机性/质量规则时直接命名精度 bug。

## Minimum evidence

- 原始媒体 identity、rendered template、processor/model revision、input ids、grid/visual tokens、sampling/seed；
- 权重 identity、dtype/quant、KV dtype、attention/backend、compile/graph 和 DP/TP/PP；
- exact GPU/NPU product、软件兼容行、supported-model/feature 证据；
- output token ids、finish reason、processed token count、任务质量；政策允许时保存 selected logits/hidden summaries 与首次分歧层；
- 单设备 eager→graph→多卡的阶梯结果；
- 每 rank collective type/count/dtype/order、错误、阶段 timeline 与 raw benchmark window。

## Layer hypothesis

1. **Input/Processor mismatch：** revision、chat template、resize/grid 或 media decode 不同；
2. **Weight/config mismatch：** checkpoint、dtype/quant、RoPE/MRoPE、KV 或 sampling 参数不同；
3. **Unsupported operator/dtype/fallback：** 某端缺 kernel/operator、发生精度/性能不同的 fallback 或 graph 路径；
4. **Numerical accumulation：** 支持的不同实现在容差外首次分歧，并由 sampling 放大；
5. **Communication imbalance/correctness：** 多 rank count/order/topology 或 rank-local shape 不一致；
6. **Measurement mismatch：** GPU/NPU 使用了不同 arrival、窗口、warm-up、cache 或 profiler 状态。

## Falsification test

- 在两端导出并比较 processor 边界 shape/count/hash；不一致时停止设备层分析；
- 固定 greedy 或确定性 sampling，从单请求 eager 开始，逐步开启 dtype/quant、graph 和多卡；
- 对相同输入比较第一个允许采集的中间边界，不从最终文本倒猜；
- 把失败 operator 缩成官方支持范围内的最小 shape/dtype repro；
- 单卡一致、多卡分歧时运行独立 NCCL/HCCL collective 并核对每 rank type/count/order；
- 性能分歧使用同 raw JSONL/完成窗口，关闭 profiler 复验，避免工具/窗口差异。

## GPU observation

待采集：锁定 vLLM/CUDA/PyTorch/driver 环境下的 processor input、GPUModelRunner selected backend、CUDA Graph mode、代表 kernel 与 NCCL rank trace、selected numerical summaries。GPU 只作为一个 reference implementation，不自动等于数学真值。

## NPU observation

待采集：锁定 vLLM-Ascend/CANN/torch-npu/triton-ascend/NNAL 行、exact product/SOC、NPUModelRunner/Ascend operator、ACLGraph mode、HCCL rank trace与同一 numerical boundary。仅有用户标签“910C”而无 exact product/SOC 时保持 unknown，不选择或外推 A3 结论。

## Corrective options

- 对齐 model/processor/template/weight/config 与确定性 sampling；
- 选择官方支持的 dtype/quant/operator/attention/graph 组合，或设置明确且已验证的 eager fallback；
- 为数值差异定义任务相关容差/质量门，必要时提高关键层精度而非全局盲目切 dtype；
- 修复 rank-local shape、collective count/order 与拓扑/负载不均；
- 将平台特定最优配置分别维护，不强求 kernel/operator/graph 完全同构；
- 若只是测量面不同，重跑同 raw JSONL/窗口而不改运行时。

## Regression test

建立 canonical 质量集和性能 mix：单图/多图、分辨率/grid 阶梯、长上下文、不同输出长度、eager/graph、单卡/多卡。先比较 processor 与任务质量，再比较 TTFT/TPOT/E2E/Goodput、峰值内存与 per-rank skew。正确性回归必须先于性能发布，并保留每个未支持组合的预期失败。

## Escalation boundary

- processor/input 首先分歧：model/processor owner；
- 官方支持组合在单设备 eager 的确定性中间边界首次超容差：backend numerical/model owner；
- unsupported operator/dtype/graph 且支持矩阵声称支持：backend maintainer，附最小 repro；
- 仅多卡分歧或 hang：communication/platform owner，附净化 rank evidence；
- 无 exact NPU product/软件行或 GPU/NPU workload 不同：不发布迁移结论，先补环境/实验身份。

相关入口：[场景决策与迁移检查](../textbook/07-performance-and-troubleshooting/04-scenario-decisions.md)、[可移植性边界](../textbook/06-gpu-and-ascend-backends/05-portability-boundaries.md)、[兼容矩阵](../reference/compatibility-matrix.md)。
