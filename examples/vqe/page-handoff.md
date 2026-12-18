# 变分量子本征求解器（VQE）

这个例子用一个量子比特演示怎样把哈密顿量和带参数的试探线路交给 `vqe()`，再读取优化后的能量与角度。哈密顿量是 −0.8Z − 0.6X，其最小本征值为 −1。能量按给定系数的单位计算，本例采用无量纲系数。

`initial` 按线路的参数顺序提供初始角度。`result.energy` 是最优角度下的能量期望，`result.theta` 保存优化后的角度，`result.converged` 表示优化器是否报告收敛。

## 本地模拟

用 [安装与示例入口](../../README.md) 安装软件包后，复制下方代码运行。

<!-- page-check: simulator -->
```python
from qiskit import QuantumCircuit
from qiskit.circuit import Parameter

from quafu_algorithms import vqe

hamiltonian = {"Z": -0.8, "X": -0.6}
theta = Parameter("theta")
ansatz = QuantumCircuit(1)
ansatz.ry(theta, 0)

result = vqe(hamiltonian, ansatz, initial=[1.0])
print(f"Optimized energy: {result.energy:.6f}")
print(f"Angle: {result.theta[0]:.4f} rad")
print(f"Converged: {result.converged}")
```

```text
Optimized energy: -1.000000
Angle: 0.6435 rad
Converged: True
```
