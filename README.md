# QUAFU 算法包

面向 [QUAFU](https://quafu.com.cn) 的 Python 量子算法库。使用 Qiskit 构建线路并执行本地模拟，通过 QUAFU SDK 提交真机任务和读取结果。

## 安装

### 从 PyPI 安装

`0.1.0.dev8` 在 PyPI 发布后可使用以下命令。

```sh
python -m pip install "quafu-algorithms==0.1.0.dev8"
```

### 从 GitHub 安装

从固定提交安装已公开的 `0.1.0.dev7`。以下命令已在 Python 3.11.0 中验证。

```sh
python -m pip install "quafu-algorithms @ git+https://github.com/QUAFU-Quantum/quafu-algorithms.git@bbcff5b2a0858af5af973ba628dbff46593ec1d8"
```

### 从源码安装

在当前 `0.1.0.dev8` 源码检出的根目录运行。

```sh
python -m pip install .
```

两个版本都从 `quafu_algorithms` 导入。 [安装与快速开始](https://github.com/QUAFU-Quantum/quafu-algorithms/blob/main/docs/getting-started.md) · [GitHub 发行说明 v0.1.0.dev7](https://github.com/QUAFU-Quantum/quafu-algorithms/releases/tag/v0.1.0.dev7)

### 可选安装

示例默认使用 `backend="simulator"`，基础安装即可运行。调用 QUAFU 真机时，`[quafu]` 会安装 `quafu-sdk`（`>=0.3.0,<0.4`）。`0.1.0.dev8` 在 PyPI 发布后可运行以下命令。

```sh
python -m pip install "quafu-algorithms[quafu]==0.1.0.dev8"
```

如果使用 `0.1.0.dev8` 源码，在仓库根目录安装。

```sh
python -m pip install ".[quafu]"
```

已公开的 GitHub 版本 `0.1.0.dev7` 使用 `[baihua]` 可选依赖。

```sh
python -m pip install "quafu-algorithms[baihua] @ git+https://github.com/QUAFU-Quantum/quafu-algorithms.git@bbcff5b2a0858af5af973ba628dbff46593ec1d8"
```

安装后在同一环境运行 `quafu login` 完成授权。将 `backend` 设为该算法支持且账号有权使用的设备名，例如 `backend="Baihua"`。 [在 QUAFU 真机上运行](https://github.com/QUAFU-Quantum/quafu-algorithms/blob/main/docs/getting-started.md#在-quafu-真机上运行)

## 使用示例

QUAFU 官网首批接入范围为以下五项。

- [Grover 自适应搜索](https://github.com/QUAFU-Quantum/quafu-algorithms/blob/bbcff5b2a0858af5af973ba628dbff46593ec1d8/examples/grover_adaptive/page-handoff.md)
- [量子核方法](https://github.com/QUAFU-Quantum/quafu-algorithms/blob/bbcff5b2a0858af5af973ba628dbff46593ec1d8/examples/quantum_kernel/page-handoff.md)
- [变分量子分类器（VQC）](https://github.com/QUAFU-Quantum/quafu-algorithms/blob/bbcff5b2a0858af5af973ba628dbff46593ec1d8/examples/vqc/page-handoff.md)
- [量子线路玻恩机（QCBM）](https://github.com/QUAFU-Quantum/quafu-algorithms/blob/bbcff5b2a0858af5af973ba628dbff46593ec1d8/examples/qcbm/page-handoff.md)
- [最大似然振幅估计](https://github.com/QUAFU-Quantum/quafu-algorithms/blob/bbcff5b2a0858af5af973ba628dbff46593ec1d8/examples/amplitude_estimation/page-handoff.md)

以上链接对应 GitHub 发行版中的示例。该版本还附有历史实测的离线复算，以及 VQE、QAOA、量子随机数与公平抽取、Deutsch 的示例。 [首批真机实验记录](https://github.com/QUAFU-Quantum/quafu-algorithms/blob/bbcff5b2a0858af5af973ba628dbff46593ec1d8/examples/first-batch-baihua-public-records.md) · [示例目录](https://github.com/QUAFU-Quantum/quafu-algorithms/tree/bbcff5b2a0858af5af973ba628dbff46593ec1d8/examples)

## 开发与测试

在仓库根目录从源码安装并运行测试。

```sh
python -m pip install .
python -m pip check
python -I -B -X utf8 -m unittest discover -s tests
```

测试 SDK 提交与回执处理时，可在单独环境运行 `python -m pip install ".[quafu]"`，测试使用模拟响应。

### 复现页面输出

逐字核对页面输出时，使用 **Windows x64 和 CPython 3.11.0**。在全新虚拟环境中按约束文件做基础安装，再从 `0.1.0.dev8` 仓库根目录运行检查。

```sh
python -m pip install --constraint tests/constraints-page-examples.txt .
python -I -B -X utf8 examples/check_page_handoffs.py
```

Python 或数值依赖的版本不同时，部分采样计数和由计数计算的指标可能略有差异。 [创建复现环境](https://github.com/QUAFU-Quantum/quafu-algorithms/blob/main/docs/getting-started.md#复现页面输出)

## 许可

[MIT](https://github.com/QUAFU-Quantum/quafu-algorithms/blob/main/LICENSE)
