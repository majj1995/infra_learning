# 多模态推理 Infra 术语表

本表是后续模型、引擎、GPU/NPU 与排障章节的命名基线。术语若在具体框架中含义不同，章节必须写出框架限定词和版本，不得静默改写这里的通用含义。

| 术语 | 稳定定义 | 单位/边界 | 易错点 | 主要影响层 |
| --- | --- | --- | --- | --- |
| 模型（model） | 以权重参数化的计算图；执行边界是输入张量/已有状态到 logits、新 KV 等张量状态 | 模型 ID/revision/dtype，无统一物理单位；一次 model forward | 把 tokenizer、sampling 或输出序列化算进 model forward | 模型 |
| 输入语义契约（input semantics） | 与模型 revision 配套的 processor、tokenizer、template 和 special-token 规则；由引擎输入路径执行 | Token/媒体张量；原始请求到模型输入张量 | 当成模型 forward，或跨 revision 混用 | 模型契约、引擎输入路径 |
| 生成策略（generation policy） | 对 logits 应用 greedy/sampling、停止条件和输出选择的请求级规则 | Token/step、概率或阈值；logits 到选中 Token/停止决定 | 说成模型计算图自动“生成字符串” | 引擎或独立 generation policy |
| Logits | 语言模型头对每个候选词表 ID 输出的未归一化分数 | `[B,V]` 或 `[B,S,V]`；softmax 前 | 当成概率；对整个 batch 全局 argmax | 模型输出、生成策略输入 |
| `cache_position` | 当前 model input 各位置在 KV 历史中的绝对位置索引 | `token position`；Prefill 常为 `0..S-1`，Decode 常为单值 | 与 attention mask shape 等同；选 token 后提前递增 cache | 模型调用契约、生成策略 |
| Padding | 为组成规则 tensor batch 而补齐的非业务位置，由 mask 标明不可见/无效 | `position/batch`；有效长度到 batch 最大长度 | 计入业务输入 Token；忽略其张量/算子开销 | 输入路径、批处理、后端 |
| 推理引擎（engine） | 接收请求并负责编排输入语义契约、调度、批处理、缓存、模型 forward、生成策略和输出处理的软件 | 请求、Token、ms；引擎入口到引擎输出 | 误指为单个 HTTP 进程 | 引擎 |
| 设备后端（backend） | 将框架算子映射为某类设备运行时、内核、编译与通信实现的适配层 | kernel、byte、ms；算子派发到设备运行时 | 与硬件型号混为一谈 | 后端 |
| 硬件（hardware） | 实际执行计算、存储和传输的 CPU、GPU/NPU、内存与互连 | device、byte、FLOP/s、byte/s、W | 用单个利用率概括所有资源 | 硬件 |
| 请求（request） | 客户端提交的一次服务工作，包含输入、生成控制和请求身份 | `request`；约定到达至完成/失败 | 与 sequence 强制一一对应 | 引擎、指标 |
| 序列（sequence） | 模型按位置处理的一条 Token 历史及其一个生成分支 | `token/sequence`；首输入位置到当前位置 | 忽略 beam、`n>1` 或分支 | 模型、引擎 |
| 文本 Token | 当前 tokenizer/模板把文本和控制内容映射出的离散 ID/位置 | `token`；必须注明 tokenizer/revision/special token | 当成字符或单词 | 模型处理器 |
| 视觉 Token | 媒体经当前视觉处理器与编码路径后占据语言侧序列位置的表示 | `token`；处理器网格与 merge 之后 | 当成像素或原始 patch 数 | 模型处理器、模型 |
| 输入 Token | 进入语言侧上下文的文本、控制和视觉位置总数 | `token/request`；在模型输入序列边界计数 | 漏 special token，或重复加视觉占位 | 模型、引擎 |
| 输出 Token | generation policy 从模型 logits 选择/接受并由测量协议计入响应的 Token | `token/request`；注明是否含 EOS/隐藏推理 Token | 把客户端字符块当 Token | 模型、生成策略、前端、指标 |
| 批（batch） | 在一个明确边界共同处理的工作集合 | `request/batch`、`sequence/batch`、`token/step` | 不写限定词；等同并发 | 引擎、后端 |
| 并发（concurrency） | 某时刻已到达但尚未完成的在途请求数 | `request`；注明是否含排队及采样窗口 | 与最大并发配置或 batch size 混用 | 负载、引擎 |
| KV Cache | 保存历史位置每层 Key/Value 状态以供后续自回归步骤复用的缓存 | `byte`、`token`；注明层、头、dtype 与测量时点 | 把张量载荷当实际 allocator 占用 | 模型、引擎、后端 |
| Cache block | 引擎按固定 Token 容量分配/映射 KV 数据的逻辑页块 | `block`、`token/block`；具体实现限定 | 忽略尾块碎片、页表和对齐 | 引擎、后端 |
| Processor/IPC Cache | vLLM frontend/core 间复用已处理的多模态 kwargs 与 prompt updates 的缓存 | item/hash；原始媒体到模型输入之前 | 把命中等同于跳过视觉 encoder | 引擎输入路径 |
| Encoder Cache | 按多模态 identity 复用视觉 encoder 输出的缓存；Core 管引用/容量，runner 持 tensor | item、byte；encoder 输出到模态融合之前 | 与 Processor/IPC Cache 或 KV Cache 混为一谈 | 引擎、模型调用边界、后端 |
| Prefill | 对尚未缓存的输入上下文执行 model forward，建立 KV 并产生首 Token 所需 logits；Token 由生成策略选择 | `token`、`ms/request`；可为单步或 chunked | 直接等同 TTFT；说成 Prefill 自己选择 Token | 模型、引擎、后端 |
| Decode | 复用已有状态执行后续 model forward 并扩展 KV；生成策略再从 logits 选择/接受 Token | `forward`、`token`、`ms`；首 Token 之后 | 把服务 ITL 当纯 Decode forward；假定每步只接受一个 Token | 模型、引擎、后端 |
| TTFT | 同一测量面从请求起点到首个输出 Token 事件的时间；零输出请求未定义 | `ms/request`；服务端“收到→发出”或客户端“发送→收到” | 跨客户端/服务端时钟相减；零输出记 0 | 全栈 |
| ITL | 同一测量面、同一序列相邻两个输出 Token 事件之差 | `ms/interval` | 把 TTFT 纳入；按请求预平均 | Decode 与流式路径 |
| TPOT | 单请求首 Token 后，每个输出 Token 间隔的平均 | `ms/token`，要求至少 2 个输出 Token | 用 `E2E/N_out` | Decode 与调度 |
| E2E latency | 同一测量面从请求起点到独立协议终态 `t_done` 的时间，适用于成功、失败、取消与零输出 | `ms/request`；服务端与客户端分开报告 | 默认把最后 Token 当 done；跨测量面相减 | 全栈 |
| 吞吐（throughput） | 外部墙钟窗口内完成的请求或产生的 Token 数率 | `request/s` 或 `token/s` | 用内部时长之和作分母 | 全栈容量 |
| 利用率（utilization） | 指定资源、指定设备、指定采样窗口的活跃或相对峰值比例 | `%`/`[0,1]`，必须带计数器名 | “GPU 利用率”不注明 SM/DRAM/Tensor/KV | 后端、硬件 |
| Goodput | 完成事件窗口 `(w0,w1]` 内进入终态、且成功、质量通过、所有必需 SLO 指标已定义并合格的请求率 | `good request/s`；与吞吐同一测量面/窗口 | 改用 arrival/offered cohort；静默排除 TPOT 未定义的单 Token 请求 | 全栈与负载 |
| 测量面（measurement plane） | 产生同一组起止事件与单调时钟的观测位置，例如 server emit 或 client receive | client/server；一个指标内不可混用 | 跨机器或跨面直接相减 | 指标、前端、网络 |
| 验证状态（validation state） | 对一条命令、结果或结论的证据强度标记：`Verified`、`Syntax/Logic Checked`、`Hardware Required` | 每个环境与结论单独标注 | 把 CPU 测试通过外推为 GPU/NPU 实测 | 全栈与实验 |

计算定义以[公式表](formulas.md)为准，采集与聚合字段以[指标规范](metrics.md)为准，Token 形状与 KV 张量载荷以[张量基线](tensor-shapes.md)为准。
