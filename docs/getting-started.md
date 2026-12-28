# 安装与快速开始

[English](getting-started_en.md) · **简体中文**

本页用量子核方法验证 QUAFU 算法包是否安装成功。完成前四步即可在本地运行，无需 QUAFU 账号。如果还要[在真机上运行](#在-quafu-真机上运行)，安装时可直接选择带 QUAFU SDK 的版本。真机调用需要登录，会提交新任务。

## 快速开始

### 1. 准备 Python 环境

支持 Python 3.9 至 3.13。Python 3.9 使用 Qiskit 2.2 系列，直接导入时可能显示弃用提示。若要逐字复现页面输出，建议使用 Python 3.11.0 和[参考环境](#复现页面输出)中的依赖版本。

打开终端，确认 Python 版本。若系统只提供 `python3`，在激活虚拟环境之前请用它代替 `python`。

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

### 2. 安装算法包

在已激活的虚拟环境中，从 [PyPI](https://pypi.org/project/quafu-algorithms/) 安装算法包。本地模拟只需执行以下命令。

```sh
python -m pip install quafu-algorithms
```

需要使用云端模拟或真机时，可直接按[真机运行说明](#在-quafu-真机上运行)安装，无需先装基础包。

如果已有源码，也可以进入含 `pyproject.toml` 的目录，从源码安装。

```sh
python -m pip install .
```

### 3. 验证导入

安装时的包名是 `quafu-algorithms`，Python 导入名是 `quafu_algorithms`。运行下面的命令检查是否能导入并查看已安装的版本。

```sh
python -c "from importlib.metadata import version; import quafu_algorithms; print(version('quafu-algorithms'))"
```

命令能打印出当前安装的版本号，就说明导入成功。如果编辑器中仍然无法导入，请检查它和终端是否使用同一个虚拟环境。运行 `python -m pip check` 可检查已安装的依赖是否兼容。

### 4. 运行本地模拟示例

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

首次安装时，用下面的命令同时安装算法包和 QUAFU SDK。

```sh
python -m pip install "quafu-algorithms[quafu]"
```

如果 pip 提示 `does not provide the extra 'quafu'`，请参见[更新已有环境](#更新已有环境)。

使用本地源码时，改在含 `pyproject.toml` 的目录运行

```sh
python -m pip install ".[quafu]"
```

先运行 `quafu login --help` 确认能看到登录帮助，再在同一环境中运行 `quafu login` 完成浏览器授权。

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

## 环境管理与常见问题

### 更新已有环境

首次安装可跳过本节。普通安装命令可能保留已装版本。需要更新时，按用途选择一条命令。

仅在本地模拟时运行

```sh
python -m pip install --upgrade quafu-algorithms
```

需要云端模拟或真机时，使用下面的命令更新算法包并安装 SDK。这也适用于已装版本不支持 `[quafu]` 的情况。

```sh
python -m pip install --upgrade "quafu-algorithms[quafu]"
```

### 安装时连不上 PyPI

如果日志先出现 `SSLError` 或证书校验错误，随后提示找不到匹配的版本，请先检查网络、代理和系统证书。可在已激活的虚拟环境里更新 pip，再重试原安装命令。

```sh
python -m pip install --upgrade pip
```

如果更新 pip 也无法连接，可在能访问 PyPI 的电脑上从 [pip 的文件页](https://pypi.org/project/pip/#files)下载兼容当前 Python 的 wheel，复制到本机的空文件夹。在已激活虚拟环境的终端中进入该文件夹，运行下面的离线更新命令，再返回原目录重试。遇到证书错误时请保留证书校验。

```sh
python -m pip install --no-index --find-links . --upgrade pip
```

### 复现页面输出

参考环境为 **Windows x64、CPython 3.11.0**。复现本版示例时，请使用 [0.1.1 源码](https://github.com/QUAFU-Quantum/quafu-algorithms/archive/refs/tags/v0.1.1.zip)及随附的[依赖约束文件](../tests/constraints-page-examples.txt)。如果已有对应版本的源码，可直接在源码目录中操作。

在含 `pyproject.toml` 的目录打开 PowerShell。下面的命令会创建独立环境，按约束安装当前目录的源码，再运行离线检查。安装命令末尾的 `.` 表示当前目录，请保留。此环境只安装基础包。整个过程无需登录，也不会提交真机任务。

```powershell
python -m venv .venv-page
.\.venv-page\Scripts\python.exe -m pip install --constraint tests/constraints-page-examples.txt .
.\.venv-page\Scripts\python.exe -I -B -X utf8 examples/check_page_handoffs.py
```

当前检查脚本会核对 PyPI 说明、中英文 README、快速开始、各算法的复制代码和运行脚本，以及历史计数复算。Python 或数值依赖版本不同可能改变优化和采样结果。例如，两站降雨示例在参考环境中同雨 362 次、TVD 为 0.0084，在一组 Python 3.9 环境中同雨 363 次、TVD 为 0.0090。两者均采样 1,024 次，历史真机记录同雨 326 次。

## 算法接口索引

打开[算法接口索引](algorithms.md)，按任务查找输入、返回值、云端限制和可复制示例。
