# 安装与快速开始

本页用量子核方法验证 QUAFU 算法包 0.1.0.post1 的安装。完成前四步即可在本地运行，无需 QUAFU 账号。如果还要[在真机上运行](#在-quafu-真机上运行)，安装时可直接选择带 QUAFU SDK 的版本。真机调用需要登录，会提交新任务。

## 1. 准备 Python 环境

支持 Python 3.9 至 3.13。建议使用 **CPython 3.11.0** 复现网页输出。打开终端，确认 Python 版本。

```sh
python --version
```

确认版本在支持范围内，然后创建虚拟环境。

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

## 2. 安装算法包

在已激活的虚拟环境中，从 [PyPI](https://pypi.org/project/quafu-algorithms/0.1.0.post1/) 安装正式版。

```sh
python -m pip install "quafu-algorithms==0.1.0.post1"
```

如果已有 0.1.0.post1 源码，也可以进入含 `pyproject.toml` 的目录，从源码安装。

```sh
python -m pip install .
```

## 3. 验证导入

安装时的包名是 `quafu-algorithms`，Python 导入名是 `quafu_algorithms`。运行下面的命令检查是否能导入并查看已安装的版本。

```sh
python -c "from importlib.metadata import version; import quafu_algorithms; print(version('quafu-algorithms'))"
```

预期输出为 `0.1.0.post1`。若版本不符，检查终端和运行示例的编辑器是否选择了同一个虚拟环境。

## 4. 运行一个本地模拟示例

下面用 `fidelity_kernel()` 计算一个样本与两个参考样本的量子核值。每个样本有两个特征。`backend="simulator"` 和 `shots=None` 表示在本地计算精确的态重叠概率，无需采样。

将代码保存为 `kernel_quickstart.py`。

<!-- page-check: simulator -->
```python
from quafu_algorithms import fidelity_kernel

sample = [[0.0, 0.0]]
references = [[0.0, 0.0], [0.3, 0.6]]
result = fidelity_kernel(sample, references, backend="simulator", shots=None)
print(result.kernel_matrix.round(4).tolist())
```

```text
[[1.0, 0.3178]]
```

运行 `python kernel_quickstart.py` 即可得到上面的输出。返回矩阵的一行对应输入样本，两列按顺序对应两个参考样本。第一个参考样本与输入相同，核值为 `1.0`。第二个参考样本的核值约为 `0.3178`。

## 在 QUAFU 真机上运行

下面的命令会同时安装算法包和 QUAFU SDK。已安装基础包的用户也可以用它补装 SDK。

```sh
python -m pip install "quafu-algorithms[quafu]==0.1.0.post1"
```

从源码安装时，在仓库根目录运行 `python -m pip install ".[quafu]"`。安装后在同一环境运行 `quafu login` 完成浏览器授权。

将 `backend` 设为算法支持且账号有权使用的设备名。下面复用刚才的待测样本和第二个参考样本，在 Baihua 上请求 1,024 次测量。运行会创建一项真机任务，并等待当次结果。

<!-- cloud-example -->
```python
from quafu_algorithms import fidelity_kernel

result = fidelity_kernel(
    [[0.0, 0.0]], [[0.3, 0.6]], backend="Baihua", shots=1024, timeout=180,
)
print(result.kernel_matrix)
```

真机核值等于该线路的全零位串计数除以实收总次数。各算法支持的设备和执行方式见对应函数的源码说明。例如，[VQE](../src/quafu_algorithms/algorithms/vqe.py) 当前在 Baihua 上支持定参评估，须传 `max_rounds=0`。

## 复现页面输出

逐字核对页面输出时，使用 **Windows x64 和 CPython 3.11.0**。在 0.1.0.post1 源码根目录创建单独的虚拟环境，用约束文件安装基础包。

```powershell
python -m venv .venv-page
.\.venv-page\Scripts\python.exe -m pip install --constraint tests/constraints-page-examples.txt .
.\.venv-page\Scripts\python.exe -I -B -X utf8 examples/check_page_handoffs.py
```

检查会逐段比对模拟示例、安装示例和历史计数复算的输出与文档中的预期结果。Python 或数值依赖版本不同可能改变优化和采样结果。例如，两站降雨示例在参考环境中同雨 362 次、TVD 为 0.0084，在一组 Python 3.9 环境中同雨 363 次、TVD 为 0.0090。两者均采样 1,024 次，历史真机记录同雨 326 次。

## 接下来

打开[算法接口索引](algorithms.md)，按任务查找输入、返回值、云端限制和可复制示例。
