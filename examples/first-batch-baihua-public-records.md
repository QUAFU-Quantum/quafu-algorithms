# 首批五项算法的 Baihua 实验记录

以下 11 条记录来自 Baihua 真机，每条线路实收 1,024 次。链接指向 QUAFU 官方分享页。复算代码只使用已公开的计数和模型参数，在本地运行。

## 1. Grover 自适应搜索

四件货物装载方案的固定门槛真机实验。门槛为 −6 千元，优化后的四比特线路做两次 Grover 放大、测量一批。实收 1,024 次，目标位串 `0011` 命中 556 次。按货物 1 至 4 的顺序写为 `1100`，对应装第 1、2 件。命中率为 **54.30%**，约为对全部 16 种位串均匀抽取一次时命中这一个目标的 **8.69 倍**。 [查看真机实验记录 · 2026-12-05](https://quafu.com.cn/public-tasks/p7xp6fqfunxs)

<!-- page-check: replay -->
```python
hits, shots_returned = 556, 1024
rate = hits / shots_returned
print(f"命中率 {rate:.2%}，相对均匀抽取 {rate / (1 / 16):.2f} 倍")
```

```text
命中率 54.30%，相对均匀抽取 8.69 倍
```

## 2. 量子核方法

用真机采样估计参考核矩阵和查询核矩阵。每个核值是该条线路的全零计数除以实际实收。5 条线路均在 2026-12-05 执行，分别实收 1,024 次。

| 对应计算步骤 | `00` 命中 / 实收 | 页面核值 | 官方记录 |
| --- | ---: | ---: | --- |
| 参考一 × 参考二，填参考矩阵的两个对称交叉项 | 324 / 1,024 | 0.3164 | [参考样本交叉项](https://quafu.com.cn/public-tasks/fmh672kqby5h) |
| 查询一 × 参考一，查询矩阵第 1 行第 1 列 | 815 / 1,024 | 0.7959 | [查询一对参考一](https://quafu.com.cn/public-tasks/6mwdznhcy5rj) |
| 查询一 × 参考二，查询矩阵第 1 行第 2 列 | 122 / 1,024 | 0.1191 | [查询一对参考二](https://quafu.com.cn/public-tasks/mdnnh72c4wgs) |
| 查询二 × 参考一，查询矩阵第 2 行第 1 列 | 260 / 1,024 | 0.2539 | [查询二对参考一](https://quafu.com.cn/public-tasks/6wevmtga5hsu) |
| 查询二 × 参考二，查询矩阵第 2 行第 2 列 | 799 / 1,024 | 0.7803 | [查询二对参考二](https://quafu.com.cn/public-tasks/tm39ufuyxz56) |

参考矩阵的对角直接填 1。查询一更像参考一，查询二更像参考二。

<!-- page-check: replay -->
```python
def overlap(count_00, shots_returned):
    return count_00 / shots_returned

cross = overlap(324, 1024)
reference = [[1.0, cross], [cross, 1.0]]
query = [
    [overlap(815, 1024), overlap(122, 1024)],
    [overlap(260, 1024), overlap(799, 1024)],
]
print("参考核矩阵", [[round(value, 4) for value in row] for row in reference])
print("查询核矩阵", [[round(value, 4) for value in row] for row in query])
```

```text
参考核矩阵 [[1.0, 0.3164], [0.3164, 1.0]]
查询核矩阵 [[0.7959, 0.1191], [0.2539, 0.7803]]
```

## 3. 变分量子分类器 VQC

用定参模型对一件新样本进行分类。将训练好的线路用于新样本 `(0.80, 0.30)`。实收 1,024 次，`0` 有 417 次、`1` 有 607 次。这个样本的分类分数为 **59.28%**，达到 0.5 阈值，判为类别 1。本地测试集的 **45/48** 是另一项验证结果。 [查看真机实验记录 · 2026-12-03](https://quafu.com.cn/public-tasks/qac5tn3jwudz)

<!-- page-check: replay -->
```python
counts = {"0": 417, "1": 607}
score = counts["1"] / sum(counts.values())
threshold = 0.5
print(f"分类分数 {score:.2%}，预测类别 {int(score >= threshold)}")
```

```text
分类分数 59.28%，预测类别 1
```

## 4. 量子线路玻恩机 QCBM

两站降雨算例的真机采样，左位代表 A 站、右位代表 B 站。四类结果按 `00, 01, 10, 11` 对应 409、98、191、326 次，共实收 1,024 次。两站同雨 **326/1,024≈31.84%**，相对同一组线路角度的理想分布，TVD 为 **0.0365**。独立同雨基准 **22.5%** 是把合成训练记录中两站的下雨比例 50% 和 45% 相乘所得。 [查看真机实验记录 · 2026-12-03](https://quafu.com.cn/public-tasks/aav6hxrm98bp)

<!-- page-check: replay -->
```python
counts = (409, 98, 191, 326)  # 00, 01, 10, 11
ideal = (0.40000001805185603, 0.09999999603179265,
         0.15000000289391716, 0.3499999830224342)
shots_returned = sum(counts)
tvd = 0.5 * sum(
    abs(count / shots_returned - probability)
    for count, probability in zip(counts, ideal)
)
print(f"同雨 {counts[3]}/{shots_returned} = {counts[3] / shots_returned:.2%}，TVD = {tvd:.4f}")
```

```text
同雨 326/1024 = 31.84%，TVD = 0.0365
```

## 5. 最大似然振幅估计

用真机计数估计离散期权的平均收益。在同一个八格点期权算例下，用三条线路的实收计数**联合拟合**。三条均在 2026-12-05 执行，合计实收 3,072 次。

| 对应计算步骤 | `0` 计数 | `1` 命中 | 实收 | 官方记录 |
| --- | ---: | ---: | ---: | --- |
| Grover 放大 0 次，测量原始标志概率 | 551 | 473 | 1,024 | [0 次放大记录](https://quafu.com.cn/public-tasks/gjy3vumjx7cg) |
| Grover 放大 1 次，联合拟合的第二组计数 | 566 | 458 | 1,024 | [1 次放大记录](https://quafu.com.cn/public-tasks/g2vswx33h4vu) |
| Grover 放大 2 次，联合拟合的第三组计数 | 544 | 480 | 1,024 | [2 次放大记录](https://quafu.com.cn/public-tasks/y5vvntuwbc7r) |

按理想 Grover 测量模型联合拟合，原始标志位取 1 的概率为 **0.49897**。该概率在收益编码范围内，换算后的未折现到期收益一阶估计为 **0.4511**。八格点离散模型参考值为 **0.1623**，两者相差 **0.2888**。下面的本地复算使用安装后的 `quafu-algorithms`。参见[安装说明](../README.md)。

<!-- page-check: replay -->
```python
from math import pi, sin

from quafu_algorithms import estimate_amplitude

powers = (0, 1, 2)
zeros, hits = (551, 566, 544), (473, 458, 480)
shots_returned = tuple(zero + hit for zero, hit in zip(zeros, hits))
probability = estimate_amplitude(powers, hits, shots_returned)
payoff_max, scale = 0.9173707280959595, 0.125
lower = sin(pi / 4 - scale / 2) ** 2
upper = sin(pi / 4 + scale / 2) ** 2
print(f"拟合概率 {probability:.5f}")
if lower <= probability <= upper:
    payoff = payoff_max * (0.5 + (probability - 0.5) / scale)
    print(f"未折现到期收益的一阶估计 {payoff:.4f}")
else:
    print(f"概率超出编码范围 [{lower:.5f}, {upper:.5f}]，跳过收益换算")
```

```text
拟合概率 0.49897
未折现到期收益的一阶估计 0.4511
```
