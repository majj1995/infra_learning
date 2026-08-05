# CUDA / Ascend 兼容矩阵

本表固定 [GPU/NPU 后端篇](../textbook/06-gpu-and-ascend-backends/01-execution-stack-overview.md)的分析口径，不是对任意生产环境的自动认证。版本来自 2026-08-05 访问的官方版本页；运行态必须用[后端探针](../labs/backend_probe/probe.py)和目标硬件实验复核。本次 CPU 环境的安全输出保存在 [`backend-environment.json`](backend-environment.json)：两类设备均未发现，因此保持 **Hardware Required**。

## 软件行

| 用途 | vLLM / plugin | PyTorch | device extension | runtime/toolkit | `triton-ascend` | 其他依赖/工具 | 状态 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| NVIDIA CUDA 架构基线 | vLLM `0.18.0` (`bcf2be9`)，内置 CUDA platform | `2.10.0` | PyTorch CUDA | CUDA `12.9.1`；NCCL `2.27.7` 是 CUDA 12.9 兼容分析基线，实际 wheel 值须探测 | 不适用 | Nsight Systems `2025.3`；Toolkit 12.9.1 随附 `2025.1.3.140` | **Hardware Required** |
| Ascend `v0.18.0` release-notes 默认线 | vLLM / vLLM-Ascend `0.18.0` (`e18643f`) | `2.9.0` | `torch-npu 2.9.0.post1+git4c901a4`（需按 release notes 手动取得） | CANN `8.5.1`；HCCL 随该 CANN 环境核验 | `3.2.0.dev20260322`（需按 release notes 手动取得） | release notes 没有 pin 默认线 NNAL，故 **NNAL unresolved**；不能称完整可复现 | **Hardware Required** |
| Ascend `v0.18.0` CANN 9.0 升级线 | vLLM / vLLM-Ascend `0.18.0` (`e18643f`) | `2.9.0` | `torch-npu 2.9.0.post2` | CANN `9.0.0`；HCCL 随该 CANN 环境核验 | `3.2.1` | 版本化安装页另 pin NNAL `9.0.0` | **Hardware Required** |

### 为什么不能合并两行

- 上游 vLLM `v0.18.0` 的 CUDA requirement 固定 PyTorch `2.10.0`，而 vLLM-Ascend 同 release 的版本化安装页固定 PyTorch `2.9.0`。release 名相同不代表设备依赖相同。
- NVIDIA 行的 NCCL `2.27.7` 是官方声明支持 CUDA 12.9 的独立基线；vLLM 自己没有把外部 NCCL 精确版本固定为这一值，故不得把它伪装成实际 wheel 内嵌值。
- Nsight Systems `2025.3` 的 release notes 明示支持 CUDA 12.9；CUDA Toolkit `12.9.1` release notes 同时列出随附 Nsight Systems `2025.1.3.140`。两者一个是选择的分析工具版本，一个是 toolkit bundle 事实。

## Ascend 发布与 build 依赖冲突

| 来源 | 对 vLLM-Ascend `0.18.0` 的精确记录 | 本教材处理 |
| --- | --- | --- |
| `v0.18.0` Release Notes 默认线 | CANN `8.5.1`、`torch-npu 2.9.0.post1+git4c901a4`、`triton-ascend 3.2.0.dev20260322` | 保留为默认发布线；两个 dev/git wheel 均非默认可安装，NNAL 未 pin |
| `v0.18.0` Release Notes 升级条件 | CANN 升到 `9.0.0` 时，`torch-npu` 必须同步升到 `2.9.0.post2`，`triton-ascend` 必须同步升到 `3.2.1` | 三项作为同一升级动作，不允许只升级 CANN |
| 版本化 `v0.18.0` Installation | CANN/NNAL `9.0.0`、PyTorch `2.9.0`、`torch-npu 2.9.0.post2`；没有列 `triton-ascend` | 与 release notes 的 `triton-ascend 3.2.1` 合并形成上表 CANN 9.0 升级线 |
| tag `v0.18.0` `pyproject.toml` build-system | PyTorch `2.9.0`、`torch-npu==2.9.0`、`triton-ascend==3.2.0` | **精确 build 依赖冲突**：两项都不同于发布运行线；不可把 build isolation 的解析结果当作已验证运行组合 |

上述资料不组成一条自动可安装的万能组合。默认线缺少 NNAL pin；升级线需要同时满足 release notes 的 Triton 要求和安装页的 CANN/NNAL 要求；tag `pyproject.toml` 又固定了不同的 build 依赖。部署必须明确选择一条运行线，并在 source build 时控制 build isolation/系统依赖，禁止从不同列随意拼装。

## Atlas A2 / A3 与未知“910C”标签

| 教材标签 | 官方 `v0.18.0` 页面可证明的范围 | 容器/build 线索 | 不可外推的结论 | 状态 |
| --- | --- | --- | --- | --- |
| Atlas A2 | CPU-only build 示例明确 `SOC_VERSION=ascend910b1`；常规 A2 image 为 `v0.18.0` | A2 构建/镜像行 | 不能代表每个产品、固件和拓扑均已验证 | **Hardware Required** |
| Atlas A3 | CPU-only build 示例明确 `SOC_VERSION=ascend910_9391`；A3 image 为 `v0.18.0-a3` | A3 专用构建/镜像行 | 只适用于来源明示的 Atlas A3 | **Hardware Required** |
| 用户只提供“910C” | 官方 `v0.18.0` 页面没有给出“910C”到 Atlas A3 或 `ascend910_9391` 的映射 | **unknown**；先取得 exact product/SOC | 在确认前不得选择 A3 image 或 `SOC_VERSION` | **Hardware Required** |

模型还必须通过版本化的 [Supported Models](https://docs.vllm.ai/projects/ascend/en/v0.18.0/user_guide/support_matrix/supported_models.html)核验 A2/A3 与特性列。硬件家族被支持不代表任意模型、量化和 graph mode 的组合均被支持。

## 上机核验清单

1. 保存探针 JSON；核对 `torch`、`torch_npu`、`vllm`、`vllm_ascend`、CUDA/CANN/NCCL（若 API 可读）和设备名。
2. 核对驱动/固件、容器 image digest、SoC/product name 与卡间拓扑；这些字段不由安全探针采集。
3. 单卡 eager 验证模型、dtype、量化和多模态；再分别启用 compile/graph。
4. 多卡前独立验证 NCCL/HCCL collective 的 rank、dtype、count 与顺序。
5. 保存设备 profiler trace、峰值内存、TTFT/ITL/吞吐；没有目标硬件证据的格子保持 **Hardware Required**。

## 生产准入门

按以下顺序逐门放行，任一门失败都停止做跨后端性能结论：

1. **身份门**：取得 exact product/SOC、驱动/固件、容器 digest 与拓扑；“910C”营销/业务标签本身不通过。
2. **兼容门**：整行选择上表软件组合，核对实际 wheel/build 依赖；不从默认线、升级线和 build-system 行混装。
3. **功能门**：固定模型与 processor revision，单卡 eager 跑通 canonical request，记录首个不一致的 tensor/token 边界。
4. **特性门**：分别验证量化、多模态、compile/graph 和 TP/PP/DP；一个特性通过不能代理另一特性。
5. **容量门**：分阶段记录权重、KV、activation/workspace、graph buffer 和 allocator reserved/live。
6. **性能门**：用同一 workload 与[指标规范](metrics.md)比较 TTFT、ITL/TPOT、吞吐、Goodput 和质量；GPU 参数只作为 Ascend 实验候选，不是结论。

通过 1–4 只能说明兼容与功能，不能把状态写成性能 `Verified`；通过 5–6 且保留原始事件与 profiler 证据后，才可发布该精确环境的结果。

## 官方来源

- [vLLM v0.18.0 GPU installation](https://docs.vllm.ai/en/v0.18.0/getting_started/installation/gpu/)
- [vLLM v0.18.0 CUDA requirements](https://raw.githubusercontent.com/vllm-project/vllm/v0.18.0/requirements/cuda.txt)
- [vLLM v0.18.0 Dockerfile](https://github.com/vllm-project/vllm/blob/v0.18.0/docker/Dockerfile)
- [CUDA Toolkit 12.9.1 release notes](https://docs.nvidia.com/cuda/archive/12.9.1/cuda-toolkit-release-notes/index.html)
- [Nsight Systems 2025.3 release notes](https://docs.nvidia.com/nsight-systems/2025.3/ReleaseNotes/index.html)
- [NCCL 2.27.7 release notes](https://docs.nvidia.com/deeplearning/nccl/archives/nccl_2277/release-notes/rel_2-27-7.html)
- [vLLM-Ascend v0.18.0 release notes](https://docs.vllm.ai/projects/ascend/en/v0.18.0/user_guide/release_notes.html)
- [vLLM-Ascend v0.18.0 installation](https://docs.vllm.ai/projects/ascend/en/v0.18.0/installation.html)
- [vLLM-Ascend versioning policy](https://docs.vllm.ai/projects/ascend/en/latest/community/versioning_policy.html)
- [vLLM-Ascend v0.18.0 `pyproject.toml`](https://github.com/vllm-project/vllm-ascend/blob/v0.18.0/pyproject.toml)
- [CANN 9.0.0 release notes](https://www.hiascend.com/document/detail/en/CANNCommunityEdition/900/releasenote/release-notes.md)
