# Grover 自适应搜索

在载重上限内挑选价值最高的货物组合，演示自适应更新门槛和固定门槛采样。

`scores` 按候选编号排列，分值越小越好。`index` 和 `score` 给出选中的候选及其分值，`rounds` 保存每轮门槛和计数，`stop_reason` 说明如何停止。

## 本地模拟

从仓库根目录运行脚本，或将下方完整代码复制到 Python 文件运行。安装说明见[包 README](../../README.md)。预期输出使用 Python 3.11.0。

```sh
python -X utf8 examples/grover_adaptive/run_loading.py
```

<!-- page-check: simulator -->
```python
import numpy as np

from quafu_algorithms import grover_adaptive_search

weights = np.array([2, 3, 4, 5])
values = np.array([3, 4, 5, 6])
capacity = 5

# 第 i 列取候选编号的第 i 位，对应第 i+1 件货物。
loads = (np.arange(16)[:, None] >> np.arange(4)) & 1
scores = np.where(loads @ weights <= capacity, -(loads @ values), 1)

result = grover_adaptive_search(
    scores, max_failures=8, backend="simulator", rng=np.random.default_rng(2)
)
print(f"候选编号：{result.index}")
print(f"装载方案：{loads[result.index].tolist()}")
print(f"候选得分：{result.score:.1f}")
print(f"门槛记录：{list(result.thresholds)}")

# 只装第 4 件货的得分是 −6。固定这个门槛，做两次放大并测量一轮。
fixed = grover_adaptive_search(
    scores, backend="simulator", shots=1024, threshold=-6,
    iterations=2, max_rounds=1, rng=np.random.default_rng(2),
)
round_result = fixed.rounds[0]
print(f"固定门槛：{round_result.threshold:g}，Grover 迭代：{round_result.iterations} 次")
print(f"本地实收：{round_result.shots_returned}，命中：{round_result.hits}，命中率：{round_result.hit_rate:.2%}")
```

```text
候选编号：3
装载方案：[1, 1, 0, 0]
候选得分：-7.0
门槛记录：[1.0, 0.0, -3.0, -6.0, -7.0]
固定门槛：-6，Grover 迭代：2 次
本地实收：1024，命中：925，命中率：90.33%
```

## 真机实验记录

[查看公开实验记录和离线复算](../first-batch-baihua-public-records.md)。
