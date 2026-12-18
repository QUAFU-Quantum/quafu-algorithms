# 安装与快速开始

安装 QUAFU 算法包后，可以在本地模拟器上运行首批五篇算法页的示例。本页先用量子核方法验证安装，全程无需 QUAFU 账号或 API Token。

## 1. 准备 Python 环境

本页使用 **Python 3.11.0** 验证。打开终端，确认 Python 和 Git 可用。

```sh
python --version
git --version
```

确认第一条命令输出 `Python 3.11.0`，然后创建虚拟环境。

```sh
python -m venv .venv
```

在 Windows PowerShell 中激活环境。

```powershell
.\.venv\Scripts\Activate.ps1
```

在 macOS 或 Linux 的 Bash、Zsh 中激活环境。

```sh
source .venv/bin/activate
```

## 2. 从固定提交安装

在已激活的虚拟环境中运行以下命令。完整提交 SHA 固定了安装版本。 [GitHub 发行说明 v0.1.0.dev7](https://github.com/QUAFU-Quantum/quafu-algorithms/releases/tag/v0.1.0.dev7)

```sh
python -m pip install "quafu-algorithms @ git+https://github.com/QUAFU-Quantum/quafu-algorithms.git@bbcff5b2a0858af5af973ba628dbff46593ec1d8"
```

## 3. 验证导入

安装时的包名是 `quafu-algorithms`，Python 导入名是 `quafu_algorithms`。运行下面的命令检查是否能导入并查看已安装的版本。

```sh
python -c "from importlib.metadata import version; import quafu_algorithms; print(version('quafu-algorithms'))"
```

这个版本的预期输出为 `0.1.0.dev7`。

## 4. 运行一个本地模拟示例

下面用 `fidelity_kernel()` 计算一个样本与两个参考样本的量子核值。每个样本有两个特征。`backend="simulator"` 和 `shots=None` 表示在本地计算精确的态重叠概率，无需采样。

将代码保存为 `kernel_quickstart.py`。

```python
from quafu_algorithms import fidelity_kernel

sample = [[0.0, 0.0]]
references = [[0.0, 0.0], [0.3, 0.6]]
result = fidelity_kernel(sample, references, backend="simulator", shots=None)
print(result.kernel_matrix.round(4).tolist())
```

```sh
python kernel_quickstart.py
```

预期输出

```text
[[1.0, 0.3178]]
```

返回矩阵的一行对应输入样本，两列按顺序对应两个参考样本。第一个参考样本与输入相同，核值为 `1.0`。第二个参考样本的核值约为 `0.3178`。

## 在 QUAFU 真机上运行

按 [README 的可选安装步骤](../README.md#可选安装) 安装 SDK 并完成浏览器授权。将 `backend` 设为算法支持且账号有权使用的设备名。下面复用刚才的待测样本和第二个参考样本，在 Baihua 上请求 1,024 次测量。运行会创建一项真机任务，并等待当次结果。

```python
from quafu_algorithms import fidelity_kernel

result = fidelity_kernel(
    [[0.0, 0.0]], [[0.3, 0.6]], backend="Baihua", shots=1024, timeout=180,
)
print(result.kernel_matrix)
```

真机核值等于该线路的全零位串计数除以实收总次数。各算法支持的设备和执行方式见对应函数的源码说明。例如，[VQE](../src/quafu_algorithms/algorithms/vqe.py) 当前在 Baihua 上支持定参评估，须传 `max_rounds=0`。

## 接下来

通过[使用示例](../README.md#使用示例)查看首批五项算法的输入、返回值和运行示例。各示例共用这里创建的 Python 环境。
