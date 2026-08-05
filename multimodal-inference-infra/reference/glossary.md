# 多模态推理 Infra 术语表

本表是后续模型、引擎、GPU/NPU 与排障章节的命名基线。术语若在具体框架中含义不同，章节必须写出框架限定词和版本，不得静默改写这里的通用含义。

| 术语 | 稳定定义 | 单位/边界 | 易错点 | 主要影响层 |
| --- | --- | --- | --- | --- |
| 模型（model） | 参数化计算图及与其语义绑定的权重、处理器和生成规则 | 模型 ID/revision/dtype，无统一物理单位；张量语义边界 | 只记权重名，漏处理器和模板 | 模型 |
| 推理引擎（engine） | 接收请求并负责编排输入处理、调度、批处理、缓存、模型执行和输出处理的软件 | 请求、Token、ms；引擎入口到引擎输出 | 误指为单个 HTTP 进程 | 引擎 |
| 设备后端（backend） | 将框架算子映射为某类设备运行时、内核、编译与通信实现的适配层 | kernel、byte、ms；算子派发到设备运行时 | 与硬件型号混为一谈 | 后端 |
| 硬件（hardware） | 实际执行计算、存储和传输的 CPU、GPU/NPU、内存与互连 | device、byte、FLOP/s、byte/s、W | 用单个利用率概括所有资源 | 硬件 |
| 请求（request） | 客户端提交的一次服务工作，包含输入、生成控制和请求身份 | `request`；约定到达至完成/失败 | 与 sequence 强制一一对应 | 引擎、指标 |
| 序列（sequence） | 模型按位置处理的一条 Token 历史及其一个生成分支 | `token/sequence`；首输入位置到当前位置 | 忽略 beam、`n>1` 或分支 | 模型、引擎 |
| 文本 Token | 当前 tokenizer/模板把文本和控制内容映射出的离散 ID/位置 | `token`；必须注明 tokenizer/revision/special token | 当成字符或单词 | 模型处理器 |
| 视觉 Token | 媒体经当前视觉处理器与编码路径后占据语言侧序列位置的表示 | `token`；处理器网格与 merge 之后 | 当成像素或原始 patch 数 | 模型处理器、模型 |
| 输入 Token | 进入语言侧上下文的文本、控制和视觉位置总数 | `token/request`；在模型输入序列边界计数 | 漏 special token，或重复加视觉占位 | 模型、引擎 |
| 输出 Token | 模型生成并由测量协议计入响应的 Token | `token/request`；注明是否含 EOS/隐藏推理 Token | 把客户端字符块当 Token | 模型、前端、指标 |
| 批（batch） | 在一个明确边界共同处理的工作集合 | `request/batch`、`sequence/batch`、`token/step` | 不写限定词；等同并发 | 引擎、后端 |
| 并发（concurrency） | 某时刻已到达但尚未完成的在途请求数 | `request`；注明是否含排队及采样窗口 | 与最大并发配置或 batch size 混用 | 负载、引擎 |
| KV Cache | 保存历史位置每层 Key/Value 状态以供后续自回归步骤复用的缓存 | `byte`、`token`；注明层、头、dtype 与测量时点 | 把张量载荷当实际 allocator 占用 | 模型、引擎、后端 |
| Cache block | 引擎按固定 Token 容量分配/映射 KV 数据的逻辑页块 | `block`、`token/block`；具体实现限定 | 忽略尾块碎片、页表和对齐 | 引擎、后端 |
| Prefill | 处理尚未缓存的输入上下文、建立 KV 并产生首个输出候选的阶段 | `token`、`ms/request`；可为单步或 chunked | 直接等同 TTFT | 模型、引擎、后端 |
| Decode | 复用已有状态并逐步扩展序列、产生后续输出 Token 的阶段 | `step`、`token`、`ms`；首 Token 之后 | 假定所有实现每步只接受一个 Token | 模型、引擎、后端 |
| TTFT | 同一测量面从请求起点到首个输出 Token 事件的时间 | `ms/request`；服务端“收到→发出”或客户端“发送→收到” | 跨客户端/服务端时钟相减 | 全栈 |
| ITL | 同一测量面、同一序列相邻两个输出 Token 事件之差 | `ms/interval` | 把 TTFT 纳入；按请求预平均 | Decode 与流式路径 |
| TPOT | 单请求首 Token 后，每个输出 Token 间隔的平均 | `ms/token`，要求至少 2 个输出 Token | 用 `E2E/N_out` | Decode 与调度 |
| E2E latency | 同一测量面从请求起点到最终完成事件的时间 | `ms/request`；服务端与客户端分开报告 | 跨测量面相减；流式/非流式终点不一致 | 全栈 |
| 吞吐（throughput） | 外部墙钟窗口内完成的请求或产生的 Token 数率 | `request/s` 或 `token/s` | 用内部时长之和作分母 | 全栈容量 |
| 利用率（utilization） | 指定资源、指定设备、指定采样窗口的活跃或相对峰值比例 | `%`/`[0,1]`，必须带计数器名 | “GPU 利用率”不注明 SM/DRAM/Tensor/KV | 后端、硬件 |
| Goodput | 在指定 offered 窗口内同时满足成功、质量和所有 SLO 的有效产出率 | `good request/s` 或明确的合规 `token/s` | 等同总吞吐；不报告 SLO | 全栈与负载 |

计算定义以[公式表](formulas.md)为准，采集与聚合字段以[指标规范](metrics.md)为准，Token 形状与 KV 张量载荷以[张量基线](tensor-shapes.md)为准。
