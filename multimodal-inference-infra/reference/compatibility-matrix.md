# CUDA / Ascend 兼容矩阵

本表固定 Task 8 的分析口径，不是对任意生产环境的自动认证。版本来自 2026-08-05 访问的官方版本页；运行态必须用[后端探针](../labs/backend_probe/probe.py)和目标硬件实验复核。本次 CPU 环境的安全输出保存在 [`backend-environment.json`](backend-environment.json)：两类设备均未发现，因此保持 **Hardware Required**。

## 选定的软件行

| 用途 | vLLM | device plugin | PyTorch | device extension | runtime/toolkit | collective | 分析工具 | 状态 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| NVIDIA CUDA 架构基线 | `0.18.0` (`bcf2be9`) | 内置 CUDA platform | `2.10.0` | PyTorch CUDA | CUDA `12.9.1` | NCCL `2.27.7` 作为 CUDA 12.9 兼容分析基线；实际 wheel 值须探测 | Nsight Systems `2025.3`；Toolkit 12.9.1 随附 `2025.1.3.140` | **Hardware Required** |
| Ascend release-specific 部署基线 | `0.18.0` | vLLM-Ascend `0.18.0` (`e18643f`) | `2.9.0` | `torch-npu 2.9.0.post2` | CANN `9.0.0`、NNAL `9.0.0` | HCCL 属 CANN 9.0 栈；运行版待设备核验 | Ascend PyTorch Profiler / MS Service Profiler | **Hardware Required** |

### 为什么不能合并两行

- 上游 vLLM `v0.18.0` 的 CUDA requirement 固定 PyTorch `2.10.0`，而 vLLM-Ascend 同 release 的版本化安装页固定 PyTorch `2.9.0`。release 名相同不代表设备依赖相同。
- NVIDIA 行的 NCCL `2.27.7` 是官方声明支持 CUDA 12.9 的独立基线；vLLM 自己没有把外部 NCCL 精确版本固定为这一值，故不得把它伪装成实际 wheel 内嵌值。
- Nsight Systems `2025.3` 的 release notes 明示支持 CUDA 12.9；CUDA Toolkit `12.9.1` release notes 同时列出随附 Nsight Systems `2025.1.3.140`。两者一个是选择的分析工具版本，一个是 toolkit bundle 事实。

## Ascend 来源冲突记录

| 来源 | 对 vLLM-Ascend `0.18.0` 的记录 | 本教材处理 |
| --- | --- | --- |
| 版本化 `v0.18.0` Installation | CANN/NNAL `9.0.0`、PyTorch `2.9.0`、`torch-npu 2.9.0.post2` | **采用**：与 release 同版本的部署说明 |
| `latest` Versioning Policy 表 | CANN `8.5.1`、PyTorch `2.9.0`、`torch_npu 2.9.0.post1+git4c901a4` | 只登记冲突，不与上一行混装；部署前向维护方复核 |
| tag `v0.18.0` `pyproject.toml` | PyTorch `2.9.0`、`torch-npu 2.9.0`、`triton-ascend 3.2.0` | 解释包构建下限/依赖；部署 overlay 仍按版本化安装页的 `post2` |

这三行之间存在发布资料不一致。为保持可复现，本教材选择 release-specific 安装页，明确显示冲突，禁止挑选不同来源字段组成“新兼容行”。

## 910B / 910C 适用范围

| 教材标签 | 官方 `v0.18.0` 页面可证明的范围 | 容器/build 线索 | 不可外推的结论 | 状态 |
| --- | --- | --- | --- | --- |
| 910B / Atlas A2 | CPU-only build 示例明确 `SOC_VERSION=ascend910b1`；常规 A2 image 为 `v0.18.0` | A2 构建/镜像行 | 不能代表每个 910B SKU、固件和拓扑均已验证 | **Hardware Required** |
| 用户口径“910C” / Atlas A3 | 官方页明确 A3 与 `SOC_VERSION=ascend910_9391`，image 为 `v0.18.0-a3` | A3 专用构建/镜像行 | 页面没有把该 SoC 声明为所有 910C 变体的总称 | **Hardware Required** |

模型还必须通过版本化的 [Supported Models](https://docs.vllm.ai/projects/ascend/en/v0.18.0/user_guide/support_matrix/supported_models.html)核验 A2/A3 与特性列。硬件家族被支持不代表任意模型、量化和 graph mode 的组合均被支持。

## 上机核验清单

1. 保存探针 JSON；核对 `torch`、`torch_npu`、`vllm`、`vllm_ascend`、CUDA/CANN/NCCL（若 API 可读）和设备名。
2. 核对驱动/固件、容器 image digest、SoC/product name 与卡间拓扑；这些字段不由安全探针采集。
3. 单卡 eager 验证模型、dtype、量化和多模态；再分别启用 compile/graph。
4. 多卡前独立验证 NCCL/HCCL collective 的 rank、dtype、count 与顺序。
5. 保存设备 profiler trace、峰值内存、TTFT/ITL/吞吐；没有目标硬件证据的格子保持 **Hardware Required**。

## 官方来源

- [vLLM v0.18.0 GPU installation](https://docs.vllm.ai/en/v0.18.0/getting_started/installation/gpu/)
- [vLLM v0.18.0 CUDA requirements](https://raw.githubusercontent.com/vllm-project/vllm/v0.18.0/requirements/cuda.txt)
- [vLLM v0.18.0 Dockerfile](https://github.com/vllm-project/vllm/blob/v0.18.0/docker/Dockerfile)
- [CUDA Toolkit 12.9.1 release notes](https://docs.nvidia.com/cuda/archive/12.9.1/cuda-toolkit-release-notes/index.html)
- [Nsight Systems 2025.3 release notes](https://docs.nvidia.com/nsight-systems/2025.3/ReleaseNotes/index.html)
- [NCCL 2.27.7 release notes](https://docs.nvidia.com/deeplearning/nccl/archives/nccl_2277/release-notes/rel_2-27-7.html)
- [vLLM-Ascend v0.18.0 release](https://github.com/vllm-project/vllm-ascend/releases/tag/v0.18.0)
- [vLLM-Ascend v0.18.0 installation](https://docs.vllm.ai/projects/ascend/en/v0.18.0/installation.html)
- [vLLM-Ascend versioning policy](https://docs.vllm.ai/projects/ascend/en/latest/community/versioning_policy.html)
- [vLLM-Ascend v0.18.0 `pyproject.toml`](https://github.com/vllm-project/vllm-ascend/blob/v0.18.0/pyproject.toml)
- [CANN 9.0.0 release notes](https://www.hiascend.com/document/detail/en/CANNCommunityEdition/900/releasenote/release-notes.md)
