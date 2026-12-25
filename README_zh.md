# QUAFU 算法包

[English](README.md) · **简体中文**

[![PyPI](https://img.shields.io/pypi/v/quafu-algorithms.svg)](https://pypi.org/project/quafu-algorithms/)
[![Tests](https://github.com/QUAFU-Quantum/quafu-algorithms/actions/workflows/test.yml/badge.svg?branch=main)](https://github.com/QUAFU-Quantum/quafu-algorithms/actions/workflows/test.yml)
[![License](https://img.shields.io/badge/license-MIT-blue.svg)](https://github.com/QUAFU-Quantum/quafu-algorithms/blob/v0.1.0.post1/LICENSE)

QUAFU 算法包让你用 Python 在本地或 [QUAFU](https://quafu.com.cn) 平台上运行量子算法。算法包使用 Qiskit 构建和模拟线路。安装可选的 QUAFU SDK 后，还可以向云端模拟器或真机提交任务并读取结果。

## 安装

支持 Python 3.9 至 3.13。只需本地模拟时，在虚拟环境中从 [PyPI](https://pypi.org/project/quafu-algorithms/0.1.0.post1/) 安装算法包。

```sh
python -m pip install "quafu-algorithms==0.1.0.post1"
```

### 可选安装 QUAFU SDK

需要云端模拟或真机运行时，直接使用下面的命令，同时安装算法包和 SDK。

```sh
python -m pip install "quafu-algorithms[quafu]==0.1.0.post1"
```

## 快速开始

用量子核计算一个样本与两个参考样本的相似度。默认在本地模拟，无需 QUAFU 账号。

<!-- page-check: simulator -->
```python
from quafu_algorithms import fidelity_kernel

sample = [[0.0, 0.0]]
references = [[0.0, 0.0], [0.3, 0.6]]
result = fidelity_kernel(sample, references)
print(result.kernel_matrix.round(4).tolist())
```

```text
[[1.0, 0.3178]]
```

结果中的两列依次对应两个参考样本。第一个参考样本与输入完全相同，核值为 1。第二个参考样本的核值约为 0.3178。

要在真机上运行，请在已安装 SDK 的环境中执行 `quafu login`，选择支持该线路且账号有权使用的设备。

以 Baihua 为例，在函数调用中加入 `backend="Baihua", shots=1024, timeout=180`。第一对样本相同，无需测量。函数会为第二对样本提交新任务，等待任务完成并读取结果。

## 算法与示例

以下示例均提供可运行的 Python 代码和预期输出。

- [Grover 自适应搜索](https://github.com/QUAFU-Quantum/quafu-algorithms/blob/v0.1.0.post1/examples/grover_adaptive/page-handoff.md) — 在载重限制下，找出总价值最高的货物组合。
- [量子核方法](https://github.com/QUAFU-Quantum/quafu-algorithms/blob/v0.1.0.post1/examples/quantum_kernel/page-handoff.md) — 用双月牙数据比较精确计算和有限采样得到的相似度。
- [变分量子分类器（VQC）](https://github.com/QUAFU-Quantum/quafu-algorithms/blob/v0.1.0.post1/examples/vqc/page-handoff.md) — 用合成质检数据训练分类器，预测新样本的类别。
- [量子线路玻恩机（QCBM）](https://github.com/QUAFU-Quantum/quafu-algorithms/blob/v0.1.0.post1/examples/qcbm/page-handoff.md) — 从两地的合成降雨记录中学习联合分布，再抽样生成两地的降雨情况。
- [最大似然振幅估计](https://github.com/QUAFU-Quantum/quafu-algorithms/blob/v0.1.0.post1/examples/amplitude_estimation/page-handoff.md) — 估计欧式看涨期权到期收益的未折现期望值。

[安装与快速开始](docs/getting-started.md) · [算法接口](https://github.com/QUAFU-Quantum/quafu-algorithms/blob/v0.1.0.post1/docs/algorithms.md) · [Baihua 真机测量记录](https://github.com/QUAFU-Quantum/quafu-algorithms/blob/v0.1.0.post1/examples/first-batch-baihua-public-records.md) · [全部示例](https://github.com/QUAFU-Quantum/quafu-algorithms/tree/v0.1.0.post1/examples)

## 开发与测试

在仓库根目录从源码安装并运行测试。

```sh
python -m pip install .
python -m pip check
python -I -B -X utf8 -m unittest discover -s tests
```

如需复现文档中的输出，请使用 Windows x64 和 CPython 3.11.0，按[复现页面输出](docs/getting-started.md#复现页面输出)中的说明配置环境。离线检查会运行模拟示例，并用历史计数复算真机结果，不会提交新任务。

## 许可

本项目采用 [MIT 许可证](https://github.com/QUAFU-Quantum/quafu-algorithms/blob/v0.1.0.post1/LICENSE)。
