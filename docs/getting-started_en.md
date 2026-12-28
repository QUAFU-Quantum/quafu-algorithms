# Installation and quick start

**English** · [简体中文](getting-started.md)

Use the first four steps to install QUAFU Algorithms and run a quantum kernel example locally. You can do this without a QUAFU account. If you plan to use the cloud simulator or quantum hardware, choose the [installation with the QUAFU SDK](#run-on-quafu-hardware) in step 2. Running the hardware example requires signing in and submits a new job.

## Quick start

### 1. Set up Python

Use Python 3.9–3.13. Python 3.9 uses Qiskit 2.2 and may display a deprecation warning on import. For the closest match to the documented output, use Python 3.11.0 and the [reference environment](#reproduce-example-output).

In a terminal, check your Python version. If your system provides only `python3`, use it in place of `python` until you activate the virtual environment.

```sh
python --version
```

Create a virtual environment.

```sh
python -m venv .venv
```

On Windows, activate it in PowerShell.

```powershell
.\.venv\Scripts\Activate.ps1
```

On macOS or Linux, activate it in Bash or Zsh.

```sh
source .venv/bin/activate
```

### 2. Install QUAFU Algorithms

For local simulation, install the package from [PyPI](https://pypi.org/project/quafu-algorithms/) in the active environment.

```sh
python -m pip install quafu-algorithms
```

For cloud simulation or hardware access, you can go straight to the [SDK installation command](#run-on-quafu-hardware). It also installs the base package.

If you already have the source code, you can install it from the directory containing `pyproject.toml`.

```sh
python -m pip install .
```

### 3. Verify the import

The package name for pip is `quafu-algorithms`. In Python, import it as `quafu_algorithms`. The following command imports the library and prints the installed version.

```sh
python -c "from importlib.metadata import version; import quafu_algorithms; print(version('quafu-algorithms'))"
```

If the command prints a version but your editor cannot import the package, check that the editor and terminal use the same Python environment. Run `python -m pip check` to check for missing or incompatible dependencies.

### 4. Run a local simulation

Use `fidelity_kernel()` to compare one sample with two reference samples. Each sample has two features. With `backend="simulator"` and `shots=None`, the local simulator computes the exact squared overlap of the encoded states without sampling.

Save the following code as `kernel_quickstart.py`.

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

Run `python kernel_quickstart.py` to produce the output above. The row corresponds to the input sample. The columns follow the order of the references. The first reference matches the input, so its kernel value is `1.0`. The second has a kernel value of about `0.3178`.

## Run on QUAFU hardware

Install the library and the QUAFU SDK together in your virtual environment.

```sh
python -m pip install "quafu-algorithms[quafu]"
```

If pip reports `does not provide the extra 'quafu'`, see [Update an existing installation](#update-an-existing-installation).

To install from a local copy of the source, run the following command in the directory containing `pyproject.toml`.

```sh
python -m pip install ".[quafu]"
```

Run `quafu login --help` to check that the SDK command is available. Then run `quafu login` in the same environment and authorize access in your browser.

Choose a device supported by the algorithm and available to your account. Set `backend` to its name. The following example reuses the input and the second reference from step 4. **Running this code submits a new job to Baihua** and waits for the result. It requests 1,024 shots.

<!-- cloud-example -->
```python
from quafu_algorithms import fidelity_kernel

result = fidelity_kernel(
    [[0.0, 0.0]], [[0.3, 0.6]], backend="Baihua", shots=1024, timeout=180,
)
print(result.kernel_matrix)
```

The measured kernel value is the count of the all-zero bit string divided by the total number of shots returned for that circuit. Supported devices and execution modes vary by algorithm. For example, [VQE](../src/quafu_algorithms/algorithms/vqe.py) supports fixed-parameter evaluation on Baihua with `max_rounds=0`.

## Environment management and troubleshooting

### Update an existing installation

Skip this section for a fresh installation. A regular install may keep the version you already have. To update, choose the command that matches how you use the library.

For local simulation, run the following command.

```sh
python -m pip install --upgrade quafu-algorithms
```

For cloud simulation or hardware access, update the package with the SDK extra. This also works if your installed version does not recognize `[quafu]`.

```sh
python -m pip install --upgrade "quafu-algorithms[quafu]"
```

### Troubleshoot access to PyPI

If pip reports an `SSLError` or a certificate verification error followed by a message that it cannot find a matching release, check your network, proxy and system certificates. You can update pip in the active environment and retry the original installation command.

```sh
python -m pip install --upgrade pip
```

If pip still cannot connect, use a computer with access to PyPI to [download a pip wheel](https://pypi.org/project/pip/#files) compatible with your Python version. Copy the wheel to an empty directory on your computer. With the virtual environment active, switch to that directory and run the following command. Then return to the original directory and retry the installation. Keep certificate verification enabled.

```sh
python -m pip install --no-index --find-links . --upgrade pip
```

### Reproduce example output

The reference environment uses **Windows x64 and CPython 3.11.0**. Use the [0.1.1 source archive](https://github.com/QUAFU-Quantum/quafu-algorithms/archive/refs/tags/v0.1.1.zip) and its [dependency constraints](../tests/constraints-page-examples.txt). If you already have the corresponding source code, use that directory.

Open PowerShell in the directory containing `pyproject.toml`. These commands create a separate environment, install the base package from the current directory with the specified constraints, and run the offline checks. Keep the final `.` in the installation command. The checks require no login and submit no hardware jobs.

```powershell
python -m venv .venv-page
.\.venv-page\Scripts\python.exe -m pip install --constraint tests/constraints-page-examples.txt .
.\.venv-page\Scripts\python.exe -I -B -X utf8 examples/check_page_handoffs.py
```

The script checks the PyPI example, both READMEs, the quick start, the algorithm examples and scripts, and calculations from recorded counts. Python and numerical library versions can affect optimization and sampling. In the QCBM rainfall example, the reference environment produced 362 samples with rain at both sites and a total variation distance (TVD) of 0.0084. One Python 3.9 environment produced 363 such samples and a TVD of 0.0090. Both simulations used 1,024 shots. The historical hardware run recorded 326 samples with rain at both sites.

## API reference

Use the [API reference](algorithms_en.md) to find the inputs, return values, cloud execution limits and examples for your task.
