# 最大似然振幅估计

用八格点欧式看涨期权估计未折现到期收益，将模拟测量拟合值与离散模型的精确期望对照。

`amplitude_estimation()` 接收已绑定的态制备线路、Grover 算符、标志位和幂次，返回拟合概率及各组计数。`estimate_amplitude()` 可以直接用命中数和实收次数做离线拟合。收益换算先核对概率是否落在编码范围内。

## 本地模拟

从仓库根目录运行脚本，或将下方完整代码复制到 Python 文件运行。安装说明见[包 README](../../README.md)。预期输出使用 Python 3.11.0。

```sh
python -X utf8 examples/amplitude_estimation/run_amplitude_estimation.py
```

<!-- page-check: simulator -->
```python
import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit.library import StatePreparation, UCRYGate, grover_operator

from quafu_algorithms import amplitude_estimation

spot, volatility, rate, time = 2.0, 0.4, 0.05, 40 / 365
strike, scale = 1.896, 0.125
mu = np.log(spot) + (rate - volatility**2 / 2) * time
sigma = volatility * np.sqrt(time)
mean = np.exp(mu + sigma**2 / 2)
std = mean * np.sqrt(np.expm1(sigma**2))
prices = np.linspace(max(0, mean - 3 * std), mean + 3 * std, 8)
density = np.exp(-0.5 * ((np.log(prices) - mu) / sigma) ** 2) / prices
weights = density / density.sum()
payoff = np.maximum(prices - strike, 0)
payoff_max = payoff.max()
angles = 2 * (np.pi / 4 + scale * (payoff / payoff_max - 0.5))

# 三个价格比特承载八个终值的权重，q[0] 是收益标志位。
preparation = QuantumCircuit(4)
preparation.append(StatePreparation(np.sqrt(weights)), [1, 2, 3])
preparation.append(UCRYGate(angles.tolist()), [0, 1, 2, 3])
oracle = QuantumCircuit(4)
oracle.z(0)
amplify = grover_operator(oracle, state_preparation=preparation)

result = amplitude_estimation(
    preparation, amplify, objective_qubit=0, powers=(0, 1, 2),
    shots=1024, seed=3, confidence_level=0.95,
)
intervals = [(round(lo, 5), round(hi, 5)) for lo, hi in result.confidence_intervals]
probability = result.amplitude
print(f"Grover 次数：{result.powers}")
print(f"命中：{result.hits}，实收：{result.shots}")
print(f"拟合概率：{probability:.5f}，近似 95% 区间：{intervals}")
lower = np.sin(np.pi / 4 - scale / 2) ** 2
upper = np.sin(np.pi / 4 + scale / 2) ** 2
if lower <= probability <= upper:
    decoded = payoff_max * (0.5 + (probability - 0.5) / scale)
    print(f"未折现到期收益的一阶估计：{decoded:.4f}")
else:
    print(f"拟合概率超出编码范围 [{lower:.5f}, {upper:.5f}]，跳过收益换算。")
print(f"离散模型的精确到期收益期望：{weights @ payoff:.4f}")
```

```text
Grover 次数：(0, 1, 2)
命中：(467, 644, 327)，实收：(1024, 1024, 1024)
拟合概率：0.46121，近似 95% 区间：[(0.45608, 0.46638)]
未折现到期收益的一阶估计：0.1740
离散模型的精确到期收益期望：0.1623
```

## 真机实验记录

如需复算 [Baihua 三条线路的历史计数](../first-batch-baihua-public-records.md)，请单独运行以下命令。它只做离线拟合，无需登录，也不会提交新任务。

```sh
python -X utf8 examples/amplitude_estimation/run_amplitude_estimation.py --replay
```
