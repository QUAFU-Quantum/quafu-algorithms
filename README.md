# QUAFU 算法包

面向 [QUAFU](https://quafu.com.cn) 的 Python 量子算法库。使用 Qiskit 构建线路并执行本地模拟，通过 QUAFU SDK 提交真机任务和读取结果。

## 安装

支持 Python 3.9 至 3.13。要复现官网示例的输出，建议使用 Windows x64 和 CPython 3.11.0。[安装与快速开始](https://github.com/QUAFU-Quantum/quafu-algorithms/blob/v0.1.0/docs/getting-started.md) · [九项算法接口](https://github.com/QUAFU-Quantum/quafu-algorithms/blob/v0.1.0/docs/algorithms.md)

以下 PyPI 命令适用于 0.1.0 发布后。基础安装包含本地模拟所需的依赖。

```sh
python -m pip install "quafu-algorithms==0.1.0"
```

通过 QUAFU 云端模拟器或真机运行时，安装带有 QUAFU SDK 的版本。

```sh
python -m pip install "quafu-algorithms[quafu]==0.1.0"
```

已有源码时，在含 `pyproject.toml` 的目录执行 `python -m pip install .`，需要云端执行时用 `python -m pip install ".[quafu]"`。

## 使用示例

计算一个样本与两个参考样本的相似度。默认的 `backend="simulator"` 在本地运行，无需账号。

<!-- page-check: simulator -->
```python
from quafu_algorithms import fidelity_kernel

result = fidelity_kernel([[0.0, 0.0]], [[0.0, 0.0], [0.3, 0.6]])
print(result.kernel_matrix.round(4).tolist())
```

```text
[[1.0, 0.3178]]
```

云端执行前，请在同一环境运行 `quafu login`。在上例的函数调用中加入 `backend="Baihua", shots=1024, timeout=180`，会为不同的样本对提交新测量并读取结果。设备可用性取决于算法和账号权限。[查看真机调用](https://github.com/QUAFU-Quantum/quafu-algorithms/blob/v0.1.0/docs/getting-started.md#在-quafu-真机上运行)

## 算法与示例

包内包含九项算法。官网首批五项的完整示例如下。

- [Grover 自适应搜索](https://github.com/QUAFU-Quantum/quafu-algorithms/blob/v0.1.0/examples/grover_adaptive/page-handoff.md)
- [量子核方法](https://github.com/QUAFU-Quantum/quafu-algorithms/blob/v0.1.0/examples/quantum_kernel/page-handoff.md)
- [变分量子分类器（VQC）](https://github.com/QUAFU-Quantum/quafu-algorithms/blob/v0.1.0/examples/vqc/page-handoff.md)
- [量子线路玻恩机（QCBM）](https://github.com/QUAFU-Quantum/quafu-algorithms/blob/v0.1.0/examples/qcbm/page-handoff.md)
- [最大似然振幅估计](https://github.com/QUAFU-Quantum/quafu-algorithms/blob/v0.1.0/examples/amplitude_estimation/page-handoff.md)

另外四项为 VQE、QAOA、量子随机数与公平抽取、Deutsch。 [首批真机实验记录](https://github.com/QUAFU-Quantum/quafu-algorithms/blob/v0.1.0/examples/first-batch-baihua-public-records.md) · [示例目录](https://github.com/QUAFU-Quantum/quafu-algorithms/tree/v0.1.0/examples)

## 开发与测试

在仓库根目录从源码安装并运行测试。

```sh
python -m pip install .
python -m pip check
python -I -B -X utf8 -m unittest discover -s tests
```

测试 SDK 提交与回执处理时，可在单独环境运行 `python -m pip install ".[quafu]"`，测试使用模拟响应。

### 复现页面输出

逐字核对页面输出时，使用 **Windows x64 和 CPython 3.11.0**。在全新虚拟环境中按约束文件做基础安装，再从 0.1.0 仓库根目录运行检查。检查涵盖九项模拟代码、快速开始和五组历史计数复算，不会提交云端任务。

```sh
python -m pip install --constraint tests/constraints-page-examples.txt .
python -I -B -X utf8 examples/check_page_handoffs.py
```

Python 或数值依赖的版本不同时，部分采样计数和由计数计算的指标可能略有差异。 [创建复现环境](https://github.com/QUAFU-Quantum/quafu-algorithms/blob/v0.1.0/docs/getting-started.md#复现页面输出)

## 许可

[MIT](https://github.com/QUAFU-Quantum/quafu-algorithms/blob/v0.1.0/LICENSE)
