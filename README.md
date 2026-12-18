# QUAFU 算法包

面向 [QUAFU](https://quafu.com.cn) 的 Python 量子算法库。使用 Qiskit 构建线路并执行本地模拟，通过 QUAFU SDK 提交真机任务和读取结果。

## 安装

用 Git 从固定提交安装。以下命令已在 Python 3.11.0 中验证。

```sh
python -m pip install "quafu-algorithms @ git+https://github.com/QUAFU-Quantum/quafu-algorithms.git@bbcff5b2a0858af5af973ba628dbff46593ec1d8"
```

Python 导入名为 `quafu_algorithms`。验证导入并运行第一个示例见[安装与快速开始](docs/getting-started.md)，固定版本和源码链接见[发行说明](https://github.com/QUAFU-Quantum/quafu-algorithms/releases/tag/v0.1.0.dev7)。

### 可选安装

示例默认使用 `backend="simulator"`，基础安装即可运行。使用 QUAFU 真机时，加装 `[baihua]` 可选依赖，它会安装 `quafu-sdk==0.3.0`。

```sh
python -m pip install "quafu-algorithms[baihua] @ git+https://github.com/QUAFU-Quantum/quafu-algorithms.git@bbcff5b2a0858af5af973ba628dbff46593ec1d8"
quafu login
```

完成授权后，将 `backend` 设为该算法支持且账号有权使用的设备名，例如 `backend="Baihua"`。完整调用和执行条件见[在 QUAFU 真机上运行](docs/getting-started.md#在-quafu-真机上运行)。

## 使用示例

QUAFU 官网首批接入范围为以下五项。

- [Grover 自适应搜索](examples/grover_adaptive/page-handoff.md)
- [量子核方法](examples/quantum_kernel/page-handoff.md)
- [变分量子分类器（VQC）](examples/vqc/page-handoff.md)
- [量子线路玻恩机（QCBM）](examples/qcbm/page-handoff.md)
- [最大似然振幅估计](examples/amplitude_estimation/page-handoff.md)

这五项的历史实测和离线复算见[真机实验记录](examples/first-batch-baihua-public-records.md)。包内的 VQE、QAOA、量子随机数与公平抽取、Deutsch 示例可在[示例目录](examples/)查看。

## 开发与测试

在仓库根目录从源码安装并运行测试。

```sh
python -m pip install .
python -m pip check
python -I -B -X utf8 -m unittest discover -s tests
python -I -B -X utf8 examples/check_page_handoffs.py
```

在基础安装环境中运行示例检查。测试 SDK 提交与回执处理时，可在单独环境运行 `python -m pip install ".[baihua]"`，使用模拟响应。

## 许可

[MIT](LICENSE)
