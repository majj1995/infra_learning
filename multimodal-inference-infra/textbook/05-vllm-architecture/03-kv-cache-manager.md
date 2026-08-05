# KV Cache Manager：从逻辑 token 到物理 block

## 学习目标

- 沿 canonical request `R` 解释 prefix lookup、slot allocation、引用计数、回收与抢占。
- 区分 Engine Core 的 block 元数据、默认 runner 的 `InputBatch`/`MultiGroupBlockTable` 与设备 KV tensor。
- 能从逻辑 token 位置推到物理 slot，而不把 PagedAttention 误解成“移动 KV”。

## 为什么存在

[Task 6 的连续内存问题](../04-from-problems-to-vllm/03-from-contiguous-to-paged-kv.md)来自不同长度请求对大块连续 KV 空间的浪费。vLLM 把请求的逻辑 token 序列切成固定大小 block，并允许逻辑相邻 block 映射到不相邻物理 block。这样 scheduler 可以按本轮新增 token 增配 slot，完成或抢占时归还引用。

本章仍用第 1 章的单图请求 `R`：decoder prompt 长 `P`，生成 `y1,y2,y3`，block size 为 `B`。它先冷启动；随后用相同完整前缀提交 `R2`，用来观察 full-block prefix reuse。本章锁定默认 `GPUModelRunner`；`vllm/v1/worker/gpu/block_table.py::BlockTables` 只属于显式 V2 runner 分支，不画入主线。

## 调用入口

`Scheduler.schedule()` 先调用 `KVCacheManager.get_computed_blocks(request)` 查询可复用完整 block，再用 `allocate_slots(request, num_new_tokens, new_computed_blocks)` 为未计算 token 保留空间。结果进入 `SchedulerOutput` 的 block ids。默认 runner 在 `GPUModelRunner._update_states()` 调 `InputBatch.block_table.append_row(new_block_ids, req_index)`；在 `_prepare_inputs()` 中先 `commit_block_table(num_reqs)`，再 `compute_slot_mapping(req_indices, positions_np)`，最后 `commit_slot_mapping(total_num_scheduled_tokens)`。对应类是 `vllm/v1/worker/block_table.py::{MultiGroupBlockTable,BlockTable}` 与 `vllm/v1/worker/gpu_input_batch.py::InputBatch`。

`Scheduler.update_from_output()` 在请求结束时调用 cache manager 释放引用；无法为当前 RUNNING 请求分配 slot 时，scheduler 可抢占请求、释放其 block 并稍后从 WAITING 重算。

## 关键对象

| 对象 | 所有者 | 保存的状态 | 关键边界 |
| --- | --- | --- | --- |
| `KVCacheManager` | Engine Core | request→block 关系、cache groups、命中/分配策略 | 不保存设备 KV tensor |
| `BlockPool` / `KVCacheBlock` | Engine Core | 物理 block id、hash、ref count、free queue | `ref_cnt=0` 与“是否有可查 hash”是两个正交属性 |
| `KVCacheBlocks` | Core 消息 | 各 KV cache group 的 block 序列 | 是元数据，不是 KV 内容 |
| `InputBatch` | 默认 `GPUModelRunner` | persistent batch 行与 request index | 不是 Core `Request` |
| `MultiGroupBlockTable` / `BlockTable` | `InputBatch` | 每行物理 block ids 与 slot buffer | 由 `SchedulerOutput` 增量更新 |
| KV cache tensor | runner/device | attention 的真实 K/V 数据 | 由平台 attention backend 定义布局 |

当前实现允许多个 KV cache group，图中为普通单组 decoder KV 的最小情况。无 context-parallel 主线中，位置 `i` 的 block table 索引是 `req_index × max_num_blocks_per_req + floor(i/B)`。若读出物理 block `p_i`，线性 slot 是 `p_i × B + (i mod B)`；物理 block id 无须连续。

## 执行时序

1. `R` 入队后生成 full-block hashes；冷请求的 `get_computed_blocks()` 返回空。
2. scheduler 计算本轮 token budget，`allocate_slots()` 从 free queue 取得足够 block，并增加活动引用。
3. block ids 随 `SchedulerOutput` 到 runner；`_update_states()` 用 `append_row()` 建立 `R` 的 persistent row。canonical `uni` 中这是 Core 进程内直调，`mp` 时才跨 worker 进程。
4. `_prepare_inputs()` 按 `commit_block_table → compute_slot_mapping → commit_slot_mapping` 产生 attention 可消费的 slot buffer，backend 在对应 slot 写入/读取 K/V。
5. 只有可复用的完整 block 获得 hash 并进入 lookup；它在请求仍运行、`ref_cnt>0` 时也可以已经 cached。当前 token 至少留一个未命中，因此 prefix hit 不会把请求直接变成“全已计算”。
6. `R` 完成后活动引用释放；`ref_cnt=0` 的 block 进入 free queue。带 hash 的 block 仍可命中，也可在后续分配压力下先移除旧 hash 再复用；未 hash 的 partial block 只能作为空闲容量。
7. `R2` 命中相同 full blocks，只为未命中尾部与新生成 token 分配 slot。

## 状态变化

一个 block 的状态有两条轴：引用轴是 active（`ref_cnt>0`）或在 free queue（`ref_cnt=0`）；identity 轴是 unhashed 或 cached/hashable。完整 block 可在 active 时被登记 hash，释放后仍保留 hash；prefix hit 会把零引用 cached block 从 free queue 取回并增加引用；分配器复用它时则先淘汰旧 hash。完成请求会减少引用，不等于立即清零其数据。

当 `allocate_slots()` 返回 `None`，scheduler 必须改变全局计划，而不能让 Worker 越界写 KV。当前 V1 会选择抢占 RUNNING 请求、释放其 block 并将其放回等待路径；其已生成 token 仍在请求状态里，但被释放的 KV 之后需要重算。

## 输出与观测

Core 可观测的是 prefix hit token、KV cache usage、waiting/running/preemption；Worker 可观测的是 block table、slot mapping 和设备内存。不要只用“显存占用没下降”判断泄漏：零引用 cached block 仍可合法占用池空间，真正要核对的是 ref count、free block 数与请求生命周期是否一致。

TTFT 降低可能来自 prefix reuse，但必须同时记录命中 token 数；否则也可能是排队更短。KV 使用率高不是错误，`allocate_slots=None`、持续抢占与吞吐下降的组合才说明容量压力。

## 图解

```mermaid
flowchart LR
    %% pinned: vLLM v0.18.0, commit bcf2be9
    F[free and unhashed<br/>ref=0] -->|allocate| A[active<br/>ref greater than 0]
    A -->|full block gets hash| AH[active and cached<br/>ref greater than 0]
    A -->|release partial block| F
    AH -->|finish or preempt releases ref| C[free queue and cached<br/>ref=0]
    C -->|prefix hit increments ref| AH
    C -->|allocation pressure evicts old hash| F
    N[allocate_slots returns None] --> P[scheduler preempts a request]
    P --> REL[release refs]
    REL -->|full hashed blocks| C
    REL -->|unhashed partial blocks| F
    click A "https://github.com/vllm-project/vllm/blob/bcf2be96120005e9aea171927f85055a6a5c0cf6/vllm/v1/core/kv_cache_manager.py" "v0.18.0 KVCacheManager source"
    click C "https://github.com/vllm-project/vllm/blob/bcf2be96120005e9aea171927f85055a6a5c0cf6/vllm/v1/core/block_pool.py" "v0.18.0 BlockPool source"
```

```mermaid
sequenceDiagram
    %% pinned: vLLM v0.18.0, commit bcf2be9
    participant S as Scheduler
    participant K as KVCacheManager/BlockPool
    participant I as InputBatch
    participant BT as MultiGroupBlockTable/BlockTable
    participant A as Attention backend
    S->>K: get_computed_blocks(R)
    K-->>S: cached full blocks
    S->>K: allocate_slots(new tokens)
    K-->>S: physical block ids or None
    S->>I: SchedulerOutput(block ids)
    I->>BT: append_row(new_block_ids, req_index)
    BT->>BT: commit_block_table(num_reqs)
    BT->>BT: compute_slot_mapping(req_indices, positions)
    BT->>A: commit_slot_mapping then slot buffer
    A-->>A: read/write device K/V
    S->>K: free(R) on finish/preempt
```

第一图直接依据锁定 [`kv_cache_manager.py`](https://github.com/vllm-project/vllm/blob/bcf2be96120005e9aea171927f85055a6a5c0cf6/vllm/v1/core/kv_cache_manager.py) 与 [`block_pool.py`](https://github.com/vllm-project/vllm/blob/bcf2be96120005e9aea171927f85055a6a5c0cf6/vllm/v1/core/block_pool.py)，第二图依据默认旧 runner 的 [`worker/block_table.py`](https://github.com/vllm-project/vllm/blob/bcf2be96120005e9aea171927f85055a6a5c0cf6/vllm/v1/worker/block_table.py)、[`gpu_input_batch.py`](https://github.com/vllm-project/vllm/blob/bcf2be96120005e9aea171927f85055a6a5c0cf6/vllm/v1/worker/gpu_input_batch.py) 与 [`gpu_model_runner.py`](https://github.com/vllm-project/vllm/blob/bcf2be96120005e9aea171927f85055a6a5c0cf6/vllm/v1/worker/gpu_model_runner.py)。V2 `gpu/block_table.py` 仅作 opt-in 对照。

## 源码入口

- `vllm/v1/core/kv_cache_manager.py::KVCacheManager.get_computed_blocks/allocate_slots/free`
- `vllm/v1/core/block_pool.py::BlockPool`
- `vllm/v1/worker/gpu_input_batch.py::InputBatch`
- `vllm/v1/worker/block_table.py::{MultiGroupBlockTable,BlockTable}` 及 `append_row/commit_block_table/compute_slot_mapping/commit_slot_mapping`
- `vllm/v1/worker/gpu_model_runner.py::_update_states/_prepare_inputs`
- V2 opt-in 对照才是 `vllm/v1/worker/gpu/block_table.py::BlockTables`。
- scheduler 的调用点见 `vllm/v1/core/sched/scheduler.py::Scheduler.schedule`
- 以上 v0.18.0 pinned URL 见[来源登记表](../../reference/source-registry.md)。

## 实验

状态：`Syntax/Logic Checked`。运行[调度模拟器](../../labs/scheduling_simulator/simulator.py)，对比短请求/长请求、不同 block capacity 下的等待与完成顺序；再回看[Task 6 prefix reuse](../04-from-problems-to-vllm/04-prefill-scheduling-and-prefix-reuse.md)，手算 `P=10,B=4` 时最多两个完整 prompt block 可直接复用。模拟器不实现真实 block hash、ref count 或设备 KV layout，这些结论不能冒充硬件测量。

## 常见误区

- 物理 block id 必须连续；PagedAttention 的要点正是逻辑连续、物理可离散。
- 请求完成后显存应立刻下降；固定 KV pool 可保留零引用缓存 block。
- prefix cache 可命中最后一个正在扩展的 partial block；hash lookup 以可安全复用的完整 block 为边界。
- v0.18.0 默认 runner 用 `gpu/block_table.py::BlockTables`；该类属于 V2 opt-in，默认是 `worker/block_table.py` 的 `MultiGroupBlockTable/BlockTable`。
- block table 决定谁被调度；全局 admission 和 token budget 属于 Core scheduler。
- 抢占只移动状态、不损失工作；释放 KV 后恢复通常包含重算成本。

## 参考资料

- vLLM v0.18.0 的 KV manager、block pool、block table 与 PagedAttention 论文入口见[来源登记表](../../reference/source-registry.md)。
- 动机回看[连续到分页 KV](../04-from-problems-to-vllm/03-from-contiguous-to-paged-kv.md)；平台实现前看[执行栈总览](../06-gpu-and-ascend-backends/01-execution-stack-overview.md)。
