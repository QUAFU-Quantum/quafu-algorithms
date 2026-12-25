# QUAFU Algorithms

Run quantum algorithms in Python using a local simulator or [QUAFU](https://quafu.com.cn) hardware. The library uses Qiskit to build and simulate circuits. Local simulation requires no QUAFU account.

## Installation

Use Python 3.9–3.13 in a virtual environment. Choose one of the following options.

For local simulation, install the library.

```sh
python -m pip install quafu-algorithms
```

For cloud simulation or quantum hardware, install the library with the QUAFU SDK.

```sh
python -m pip install "quafu-algorithms[quafu]"
```

## Quick start

Compute the quantum kernel between one sample and two reference samples. The default backend runs locally.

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

Each column corresponds to one reference sample. The first reference matches the input exactly, so its kernel value is 1.

## Run on quantum hardware

With the SDK installed, run `quafu login` and choose a device your account can access that supports the circuit. For example, adding `backend="Baihua", shots=1024, timeout=180` to the call above submits a new job for the second pair and waits for the result. The identical pair needs no measurement.
