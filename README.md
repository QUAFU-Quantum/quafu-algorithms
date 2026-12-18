# QUAFU 算法包

在本地模拟器和 [QUAFU](https://quafu.com.cn) 平台上运行量子算法。算法包使用 Qiskit 构建线路和执行本地计算，适用的云端调用通过 QUAFU SDK 提交并读取任务。

## 安装

安装包名为 `quafu-algorithms`，Python 导入名为 `quafu_algorithms`。从 GitHub 安装和运行第一个模拟示例见[安装与快速开始](docs/getting-started.md)。开发者在本仓库根目录可通过 `python -m pip install .` 安装当前检出版本。

模拟示例可在本地直接运行。使用 QUAFU 平台时，从源码安装可选依赖 `python -m pip install ".[baihua]"`，并通过 QUAFU SDK 登录。设备名称和允许的执行方式见各函数的参数说明。云端调用会创建新任务，继续读取已有任务使用 SDK。

## 算法与示例

| 算法 | 公开入口 | 本地模拟 | 实现源码 |
| --- | --- | --- | --- |
| Grover 自适应搜索 | `grover_adaptive_search()` | [装货方案搜索](examples/grover_adaptive/page-handoff.md) | [源码](src/quafu_algorithms/algorithms/grover_adaptive.py) |
| 量子核方法 | `fidelity_kernel()` | [样本相似度](examples/quantum_kernel/page-handoff.md) | [源码](src/quafu_algorithms/algorithms/quantum_kernel.py) |
| 变分量子分类器 | `vqc()` | [训练与二分类](examples/vqc/page-handoff.md) | [源码](src/quafu_algorithms/algorithms/vqc.py) |
| 量子线路玻恩机 | `qcbm()` | [拟合与采样两站联合分布](examples/qcbm/page-handoff.md) | [源码](src/quafu_algorithms/algorithms/qcbm.py) |
| 最大似然振幅估计 | `amplitude_estimation()`、`estimate_amplitude()` | [离散期权的期望收益](examples/amplitude_estimation/page-handoff.md) | [源码](src/quafu_algorithms/algorithms/amplitude_estimation.py) |
| VQE | `vqe()` | [估计单比特哈密顿量的基态能量](examples/vqe/page-handoff.md) | [源码](src/quafu_algorithms/algorithms/vqe.py) |
| QAOA | `qaoa()` | [四点环最大割](examples/qaoa/page-handoff.md) | [源码](src/quafu_algorithms/algorithms/qaoa.py) |
| 量子随机数与公平抽取 | `qrng()`、`toeplitz_extract()`、`commit_draw()`、`fair_draw()` | [随机采样与抽取流程](examples/qrng/page-handoff.md) | [源码](src/quafu_algorithms/algorithms/qrng.py) |
| Deutsch | `deutsch()` | [判定布尔函数为常量或平衡](examples/deutsch/page-handoff.md) | [源码](src/quafu_algorithms/algorithms/deutsch.py) |

首批五项的样本计数、复算代码与设备分享链接见[真机实验记录](examples/first-batch-baihua-public-records.md)。运行记录中的复算代码可离线执行。

## 源码与验证

- `src/quafu_algorithms/algorithms/` 提供公开接口，负责输入校验和结果整理。
- `src/quafu_algorithms/implementations/qiskit/` 构建线路和算符，`adapters/qiskit/` 转换提交格式，`execution/` 负责本地执行、QUAFU SDK 调用和回执校验。
- `tests/` 包含独立算例和模拟 SDK 回执。`examples/` 提供可复制运行的示例与预期输出。

在已安装本包的环境中，从仓库根目录运行依赖和单元测试。可选云端路径测试安装 `[baihua]` 后使用模拟响应。

```sh
python -m pip check
python -I -B -X utf8 -m unittest discover -s tests
```

在只安装算法包的干净 Python 3.11.0 环境中，运行可复制示例并逐段比对输出。

```sh
python -I -B -X utf8 examples/check_page_handoffs.py
```

## 许可

[MIT](LICENSE)
