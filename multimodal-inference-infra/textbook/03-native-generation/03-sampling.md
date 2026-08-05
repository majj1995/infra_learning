# 从 Logits 到 Token：Greedy、Temperature、Top-k 与 Top-p

## 学习目标

- 区分 logits、过滤后 logits、概率和最终 token ID。
- 手算 temperature/top-k/top-p 的执行顺序。
- 用显式 generator 保证同环境、同算法下的随机可复现性。

## 为什么存在

模型 forward 不替调用方决定“最高分”还是“按分布抽样”。greedy 是 `argmax`；sampling 则需先定义如何缩放与截断候选，再从归一化分布抽取。参数、顺序或随机源任何一项隐式化，实验就无法审计。

## 输入

公开接口接收最后位置 `logits:[...,V]`。`greedy_token` 保留所有 leading dimensions；`sample_token` 另收严格正且有限的 `temperature`、可选正整数 `top_k`、可选 `0<top_p<=1`，以及调用者构造的 `torch.Generator`。

## 计算过程

执行顺序固定为：`z'=z/temperature` → top-k 把第 `k` 大阈值以下置 `-inf` → top-p 在当前候选的 softmax 概率上降序累积，保留使累计值首次达到/超过 `p` 的 crossing token → 对剩余 logits softmax → 每个 row 抽一个 ID。等号属于“已经达到”：`logits=[0,0],p=0.5` 时最小集合只有第一个排序候选，过滤后重新归一化为 `[1,0]`；Torch 与纯参考路径遵守同一边界。

数值稳定 softmax 使用 `exp(z_i-max(z)) / Σ_j exp(z_j-max(z))`。温度小于 `1` 放大差距，大于 `1` 压平分布；本 lab 拒绝 `temperature=0`，greedy 应显式调用 `greedy_token`。top-k 与 top-p 同时设置时按上述顺序组合，不把二者当等价开关。

## 输出

`greedy_token` 和 `sample_token` 都返回 leading shape 的 token ID 张量：`[B,V]→[B]`，不会把 batch 与 vocabulary 展平后只抽一个全局 token。固定 generator 只保证同软件/设备/算法路径可复现，不保证跨 backend 的 bitwise 相同随机流。

## 图解

```mermaid
flowchart LR
    Z[末位置 logits<br/>...×V] --> T[除以 temperature]
    T --> K[top-k<br/>其余置 -inf]
    K --> P[top-p<br/>保留 crossing token]
    P --> S[softmax<br/>逐 row 概率和为 1]
    S --> M[multinomial<br/>显式 generator]
    M --> I[token IDs<br/>leading shape]
    Z --> G[argmax greedy]
    G --> I
    click Z "../../labs/native_generation/sampling.py#sample_token" "查看 sampling 入口"
    click T "../../labs/native_generation/sampling.py#sample_token" "查看 temperature"
    click K "../../labs/native_generation/sampling.py#sample_token" "查看 top-k"
    click P "../../labs/native_generation/sampling.py#sample_token" "查看 top-p"
    click M "../../labs/native_generation/sampling.py#sample_token" "查看 multinomial"
    click G "../../labs/native_generation/sampling.py#greedy_token" "查看 greedy"
```

所有策略节点都链接到 [sampling.py](../../labs/native_generation/sampling.py) 的具体函数；纯 Python 参考数学与 Torch 路径采用相同过滤次序。

## 源码入口

- 公共策略：[sampling.py](../../labs/native_generation/sampling.py)
- 参数/复现/batch 测试：[test_sampling.py](../../tests/test_sampling.py)

## 实验

状态：`Syntax/Logic Checked`。当前 venv 无 PyTorch，已运行依赖无关的参考数学和 list-backed argmax 替身；命令为 `.venv/bin/python -m pytest tests/test_sampling.py -v -rs`。公开 `sample_token` 的真实 Torch 契约测试使用逐用例 `pytest.importorskip("torch")`：本机明确 skip，未来有 Torch 时自动覆盖固定 `torch.Generator`、`[B,V]`/更高 leading dims、top-k ties、top-p 等号和非法参数，不能把当前 skip 标为 `Verified`。

## 常见误区

- 对 logits 直接当概率采样，或忘记沿 vocabulary 轴 softmax。
- top-p 删除 crossing token；极端情况下会把候选集删空。
- 使用进程全局随机数却声称 fixed-generator 可复现。
- 认为 temperature `0` 是普通除法；本 lab 用显式 greedy 表达该意图。

## 参考资料

- 官方 Top-k/Top-p/Temperature 实现断言见[来源登记表](../../reference/source-registry.md)。
- generation policy 定义见[术语表](../../reference/glossary.md)。
