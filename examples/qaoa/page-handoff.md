# 量子近似优化算法（QAOA）

把四个顶点分成两组，使跨组边的总权重尽量大。四条边组成一个环，权重均为 1。`QUBOProblem.from_maxcut()` 将割值的相反数写成二次无约束二元优化（QUBO）目标，供 `qaoa()` 最小化。

`result.value` 在本地是理想概率分布下的平均能量。`result.best_value` 是 1,024 次采样中最好的能量，`result.best_solution` 给出这次采样里对应的分组。将这两个能量取负可读出各自的割值。分组 `(1, 0, 1, 0)` 让相邻顶点都处在不同组，割开全部四条边。

## 本地模拟

用 [安装与示例入口](../../README.md) 安装软件包后，复制下方代码运行。

<!-- page-check: simulator -->
```python
from quafu_algorithms import QUBOProblem, qaoa

edges = [(0, 1, 1), (1, 2, 1), (2, 3, 1), (3, 0, 1)]
problem = QUBOProblem.from_maxcut(4, edges)
result = qaoa(problem, shots=1024, seed=0)

# 取负将 QUBO 能量换回割值。
print(f"Expected cut weight: {-result.value:.6f}")
print(f"Best sampled cut weight: {-result.best_value:g}")
print(f"Best sampled assignment: {result.best_solution}")
```

```text
Expected cut weight: 3.000000
Best sampled cut weight: 4
Best sampled assignment: (1, 0, 1, 0)
```
