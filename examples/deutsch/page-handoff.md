# Deutsch 算法

用一次相干查询区分一位布尔函数是常量还是平衡。调用 `deutsch(f0, f1, shots=32, seed=3)`，传入函数在输入为 0 和 1 时的值。也可以把两比特可逆查询线路作为 `f0`，并省略 `f1`。线路以 `q[0]` 为输入，以 `q[1]` 为异或目标。

返回的 `classification` 表示分类。测得 0 的次数较多时为 `constant`（常量），测得 1 的次数较多时为 `balanced`（平衡），平票时为 `inconclusive`（不确定）。`counts` 保存各结果的次数。

## 本地模拟

用 [安装与示例入口](../../README.md) 安装软件包后，复制下方代码运行。

<!-- page-check: simulator -->
```python
from quafu_algorithms import deutsch

# 每张真值表构造一个可逆查询门，每次测量前做一次相干查询。
for f0, f1 in ((0, 0), (0, 1), (1, 0), (1, 1)):
    result = deutsch(f0, f1, shots=32, seed=3)
    print(f"f(0)={f0}, f(1)={f1}: {result.classification}, counts={result.counts}")
```

```text
f(0)=0, f(1)=0: constant, counts={'0': 32}
f(0)=0, f(1)=1: balanced, counts={'1': 32}
f(0)=1, f(1)=0: balanced, counts={'1': 32}
f(0)=1, f(1)=1: constant, counts={'0': 32}
```
