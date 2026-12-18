# 量子随机数与公平抽取

`qrng()` 对各量子比特做 Hadamard 变换和测量，返回各位串的计数。本地模拟器用可设置种子的经典随机数生成器复现采样。Toeplitz 提取需要有序的输入比特，下面用独立的短向量演示这一点。

公平抽取先用 `commit_draw()` 对名单顺序、抽取人数、计数和抽取编号生成承诺，再用 `fair_draw()` 校验承诺并依据给定种子复算结果。正式抽取需在种子公开前发布承诺，并预先公布独立种子来源和抽取规则。本例中的固定字节只用于本地复算。

## 本地模拟

用 [安装与示例入口](../../README.md) 安装软件包后，复制下方代码运行。

<!-- page-check: simulator -->
```python
from quafu_algorithms import commit_draw, fair_draw, qrng, toeplitz_extract

sample = qrng(n_qubits=3, shots=128, seed=5)
print(f"Simulator counts ({sample.shots} shots): {sample.counts}")
print(f"Toeplitz known vector: {toeplitz_extract('1011', 3, '110101')}")

candidates = ["A", "B", "C", "D", "E"]
draw_id = "local-demo"
commitment = commit_draw(candidates, 2, sample.counts, draw_id=draw_id)
print(f"Commitment: {commitment}")

# 固定字节用于演示复算。正式抽取使用预先公布来源的独立种子。
result = fair_draw(
    candidates, 2, sample.counts,
    draw_id=draw_id, commitment=commitment, public_seed=bytes(range(32)),
)
print(f"Replayed selection: {result.selected}")
```

```text
Simulator counts (128 shots): {'000': 19, '001': 19, '010': 15, '011': 13, '100': 10, '101': 16, '110': 17, '111': 19}
Toeplitz known vector: 110
Commitment: 4878ee29d6bc509c74f8faf4a2e3f2733df713ad26cbcc7f3f3dd175f8ede910
Replayed selection: ('A', 'C')
```
