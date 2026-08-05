# CUDA / Ascend 观测工具地图

先提出问题，再选择证据层。设备健康工具适合回答“设备是否可见/是否异常”，不能回答“哪个 operator 或 kernel 慢”；timeline 工具用于关联 CPU、runtime、stream、communication，kernel analyzer 才用于单个 kernel 的硬件指标。

工具能力与来源已做 `Syntax/Logic Checked`；当前机器没有 CUDA/NPU trace，所有命令输出和性能解释仍是 `Hardware Required`。生产采集前先按[兼容矩阵](compatibility-matrix.md)锁定软件行。

## 问题到工具

| 问题 | NVIDIA CUDA | Ascend CANN | 需要保留的证据 | 注意事项 |
| --- | --- | --- | --- | --- |
| 固定 raster 是否真正完成原生生成 | [Qwen2.5-VL canonical runner](../labs/native_generation/run_canonical_qwen.py) + 目标 CUDA PyTorch 环境 | 同一 runner + 已核验 torch_npu 兼容环境 | model/processor resolved commit、asset identity/SHA-256、实际 grid、逐步 phase/input/cache/position/token、最终 IDs/text/stop | CLI override 只供实验；仅完整 pinned baseline 可 `Verified`，任一 mismatch/unavailable 降为 `Syntax/Logic Checked`；两种状态都不单独证明 CUDA/NPU，硬件结论还需 backend/device 证据；不经过 vLLM |
| 框架版本、设备是否可见 | [安全后端探针](../labs/backend_probe/probe.py) | 同一探针 | JSON 的版本、设备名、validation state | 不含驱动/固件/image digest；不是 benchmark |
| CPU 准备、runtime launch、stream 空洞、通信重叠 | Nsight Systems `2025.3`，启用 CUDA/NVTX/PyTorch trace | Ascend PyTorch Profiler + MindStudio Insight | 限定时间窗的 timeline、operator/kernel/communication 事件 | 先 warm-up；trace 本身可能含 shape/name，按数据政策保管 |
| 服务请求阶段与设备事件对齐 | NVTX/框架 profiler + vLLM 请求指标 | MS Service Profiler + Ascend PyTorch Profiler | request/trace ID、TTFT/ITL 与设备时间窗 | 两栈事件名无需相同，阶段定义要相同 |
| 单 kernel/operator 为什么慢 | Nsight Compute | Ascend Profiler 的 operator/kernel 详情与 AI Core 指标 | kernel 名、shape、duration、memory/compute 指标 | 只采代表性步骤，避免全量 profile 扰动 |
| 显存/HBM 峰值、KV residency | PyTorch memory stats/snapshot + Nsight timeline | `torch_npu`/Ascend profiler memory 视图 | 权重、KV、activation/workspace 分阶段变化 | allocator reserved 不等于 live tensor bytes |
| 粗粒度设备健康 | `nvidia-smi` | `npu-smi` | 可见设备、利用率/内存/错误摘要 | 不作为算子因果证据；不要采序列号 |
| collective hang/带宽 | NCCL logs + 官方 `nccl-tests`/最小 collective | HCCL logs + 对应最小 collective | rank、world size、dtype/count、调用顺序、拓扑摘要 | 日志可能暴露地址/路径；只保存净化后的必要字段 |
| graph 是否 replay 或回退 | vLLM compile logs + Nsight Systems CUDA Graph events | vLLM-Ascend logs + Ascend profiler ACLGraph events | descriptor/shape、capture、replay、fallback reason | 首次 capture/compile 与稳态分开统计 |

## 最小取证顺序

```text
安全 probe
  -> 单设备健康
  -> 单设备 eager framework timeline
  -> compile/graph timeline
  -> 单个可疑 kernel/operator 深挖
  -> 独立 collective
  -> 多卡模型与服务级 trace 对齐
```

每步只增加一个变量，保留上一阶段结果作对照。性能记录至少写明软件兼容行、设备精确型号、模型 revision、输入/并发、warm-up、采样窗口和 profiler 开销。

证据升级顺序是“请求事件 → 服务阶段 → runtime/stream → operator/kernel → 硬件计数器”。若在较高层已经发现长 queue、processor 空洞或错误重试，不应跳过该因果证据，直接用低层 utilization 给出结论。反之，健康工具显示设备可见也不能替代一次模型 forward、graph replay 或 collective 的验证。

## 安全采集规则

- 不导出环境变量全集、主机名、用户路径、设备序列号、网卡地址或未经清洗的通信日志。
- 公开报告只保留框架版本、设备产品名、匿名 rank、时间区间和必要指标。
- profiler 文件可能含模型/算子名、shape 和调用栈；先按组织的数据政策审查，再外发。
- 没有设备 trace 时写 **Hardware Required**；`available=true` 也不等于性能/模型支持已验证。

## 官方资料

- [Nsight Systems 2025.3 User Guide](https://docs.nvidia.com/nsight-systems/2025.3/UserGuide/index.html)
- [Nsight Compute Documentation](https://docs.nvidia.com/nsight-compute/)
- [NCCL User Guide](https://docs.nvidia.com/deeplearning/nccl/archives/nccl_2283/user-guide/docs/overview.html)
- [vLLM-Ascend Service Profiling Guide](https://docs.vllm.ai/projects/ascend/en/v0.18.0/developer_guide/performance_and_debug/service_profiling_guide.html)
- [Ascend PyTorch API Documentation](https://ascend.github.io/docs/sources/pytorch/api_doc.html)
- [CANN HCCL Environment Variables](https://www.hiascend.com/document/detail/en/CANNCommunityEdition/900/API/hcclug/hcclenvref_07_0042.html)
