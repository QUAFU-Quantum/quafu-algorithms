# 量子核方法

计算双月牙样本的参考核矩阵和查询核矩阵，比较精确计算与有限采样。

输入的每行有两个特征。`kernel_matrix` 的行对应 `X_a`，列对应 `X_b`。本地的 `shots=None` 给出精确值，指定采样次数时按全零位串的频率估计核值。

## 本地模拟

从仓库根目录运行脚本，或将下方完整代码复制到 Python 文件运行。安装说明见[包 README](../../README.md)。预期输出使用 Python 3.11.0。

```sh
python -X utf8 examples/quantum_kernel/run_kernel.py
```

<!-- page-check: simulator -->
```python
import numpy as np

from quafu_algorithms import fidelity_kernel

reference = np.array([
    [1.384947521825619, 2.893917596310496],
    [1.4093625112960904, 0.8971339803897993],
])
query = np.array([
    [0.9687867483326984, 3.157607252959812],
    [1.3284344595871562, 1.3428976653603335],
])
bandwidth = 0.5

# 行是查询样本，列是参考样本。shots=None 计算精确重叠。
exact = fidelity_kernel(query, reference, bandwidth=bandwidth, backend="simulator")

# 复用固定的随机数流，依次估计参考矩阵和查询矩阵。
rng = np.random.default_rng(2)
sampled_reference = fidelity_kernel(reference, reference, bandwidth=bandwidth, shots=1024, rng=rng)
sampled_query = fidelity_kernel(query, reference, bandwidth=bandwidth, shots=1024, rng=rng)

print(f"精确查询核矩阵：{exact.kernel_matrix.round(4).tolist()}")
print(f"采样参考核矩阵：{sampled_reference.kernel_matrix.round(4).tolist()}")
print(f"采样查询核矩阵：{sampled_query.kernel_matrix.round(4).tolist()}")
```

```text
精确查询核矩阵：[[0.8276, 0.1385], [0.326, 0.8908]]
采样参考核矩阵：[[1.0, 0.2881], [0.2881, 1.0]]
采样查询核矩阵：[[0.8252, 0.1299], [0.3271, 0.8779]]
```

## 真机实验记录

[查看公开实验记录和离线复算](../first-batch-baihua-public-records.md)。
