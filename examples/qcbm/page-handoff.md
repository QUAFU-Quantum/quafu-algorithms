# 量子线路玻恩机

用两个地点的合成降雨记录拟合联合分布，再用同一线路抽样。

`mode="train"` 按位串顺序接收目标概率，并返回 `model` 与理想概率。`mode="sample"` 使用模型，返回位串计数、频率和总变差距离。

## 本地模拟

从仓库根目录运行脚本，或将下方完整代码复制到 Python 文件运行。安装说明见[包 README](../../README.md)。预期输出使用 Python 3.11.0。

```sh
python -X utf8 examples/qcbm/run_qcbm.py
```

脚本也接受 `--backend Baihua`。使用该选项需要登录 QUAFU 并具有设备权限，运行时会提交新任务。

<!-- page-check: simulator -->

```python
from quafu_algorithms import qcbm

# 位串按 00、01、10、11 排列。左位代表 A 站，右位代表 B 站。
daily_counts = (40, 10, 15, 35)
target = [count / sum(daily_counts) for count in daily_counts]
fit = qcbm(target, mode="train")
# 用原始拟合角度采样，四舍五入只用于显示。
sample = qcbm(fit.model, mode="sample", backend="simulator", shots=1024, seed=7)
ideal = {bits: round(p, 4) for bits, p in fit.probabilities.items()}
print(f"线路角度：{tuple(round(angle, 4) for angle in fit.model.angles)}")
print(f"理想概率：{ideal}")
print(f"模拟计数：{sample.counts}")
print(f"实收 {sample.shots_returned} 次，TVD = {sample.tvd:.4f}")
```

```text
线路角度：(1.5708, 0.9273, 1.9823)
理想概率：{'00': 0.4, '01': 0.1, '10': 0.15, '11': 0.35}
模拟计数：{'00': 410, '01': 107, '10': 145, '11': 362}
实收 1024 次，TVD = 0.0084
```

固定种子只能复现给定环境中的随机数流。训练使用的数值库版本不同，拟合角度的末位可能变化，从而影响采样。在 Windows x64、Python 3.9.25、NumPy 2.0.2、SciPy 1.13.1 和 Qiskit 2.2.3 下，同一示例的输出如下。

<!-- alternative-output: python3.9 -->
```text
线路角度：(1.5708, 0.9273, 1.9823)
理想概率：{'00': 0.4, '01': 0.1, '10': 0.15, '11': 0.35}
模拟计数：{'00': 409, '01': 107, '10': 145, '11': 363}
实收 1024 次，TVD = 0.0090
```

## 真机实验记录

[查看公开实验记录和离线复算](../first-batch-baihua-public-records.md)。
