# 变分量子分类器

用双特征的合成质检样本训练二分类器，检查留出集准确率，再预测一个新样本。

`mode="train"` 接收 `(features, label)` 训练行并返回 `model`，`mode="predict"` 使用该模型，返回新样本的 `label` 和 `probability`。

## 本地模拟

从仓库根目录运行脚本，或将下方完整代码复制到 Python 文件运行。安装说明见[包 README](../../README.md)。预期输出使用 Python 3.11.0。

```sh
python -X utf8 examples/vqc/run_vqc.py
```

脚本也接受 `--backend Baihua`。使用该选项需要登录 QUAFU 并具有设备权限，运行时会提交新任务。

<!-- page-check: simulator -->

```python
from random import Random

from quafu_algorithms import VQCModel, vqc

rng = Random(42)
features = [(rng.random(), rng.random()) for _ in range(120)]
# 两个特征恰有一个达到对应门槛时，将合成样本标为缺陷。
rows = [(x, int((x[0] >= 0.58) != (x[1] >= 0.43))) for x in features]
fit = vqc(rows[:72], mode="train")
test_rows = rows[72:]
correct = sum(
    vqc(x, mode="predict", model=fit.model).label == label
    for x, label in test_rows
)
print(f"测试集判对 {correct}/{len(test_rows)}")

# 复用历史实验的三位小数角度，保留训练时设定的分类阈值。
model = VQCModel(tuple(round(angle, 3) for angle in fit.model.theta), threshold=fit.model.threshold)
predicted = vqc((0.80, 0.30), mode="predict", model=model)
print(f"线路角度：{model.theta}")
print(f"理想预测：类别 {predicted.label}，概率 {predicted.probability:.6f}")
```

```text
测试集判对 45/48
线路角度：(-0.156, 0.254)
理想预测：类别 1，概率 0.629412
```

## 真机实验记录

[查看公开实验记录和离线复算](../first-batch-baihua-public-records.md)。
