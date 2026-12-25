# QUAFU Algorithms

**English** · [简体中文](https://github.com/QUAFU-Quantum/quafu-algorithms/blob/v0.1.0.post1/README_zh.md)

[![PyPI](https://img.shields.io/pypi/v/quafu-algorithms.svg)](https://pypi.org/project/quafu-algorithms/)
[![Tests](https://github.com/QUAFU-Quantum/quafu-algorithms/actions/workflows/test.yml/badge.svg?branch=main)](https://github.com/QUAFU-Quantum/quafu-algorithms/actions/workflows/test.yml)
[![License](https://img.shields.io/badge/license-MIT-blue.svg)](https://github.com/QUAFU-Quantum/quafu-algorithms/blob/v0.1.0.post1/LICENSE)

QUAFU Algorithms is a Python library for running quantum algorithms locally and on [QUAFU](https://quafu.com.cn). It uses Qiskit to build and simulate circuits. The optional QUAFU SDK submits jobs to the cloud simulator or quantum hardware and retrieves the results.

## Installation

QUAFU Algorithms supports Python 3.9–3.13. For local simulation, install the package from [PyPI](https://pypi.org/project/quafu-algorithms/0.1.0.post1/) in a virtual environment.

```sh
python -m pip install "quafu-algorithms==0.1.0.post1"
```

### Optional QUAFU SDK

For cloud simulation or hardware access, use the following command instead. It installs both the algorithm library and the SDK.

```sh
python -m pip install "quafu-algorithms[quafu]==0.1.0.post1"
```

## Getting started

Compute the quantum kernel between one sample and two reference samples. The default backend runs locally without a QUAFU account.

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

Each column corresponds to one reference sample. The first reference matches the input exactly, so its kernel value is 1. The second has a kernel value of about 0.3178.

To use quantum hardware, run `quafu login` in the environment with the SDK installed. Choose a device that supports the circuit and that your account can access.

For example, add `backend="Baihua", shots=1024, timeout=180` to the function call. The first pair requires no measurement. The function submits a new job for the second pair and waits for the result.

## Examples

The following examples include Python code and expected output. The guides are in Chinese.

- [Grover adaptive search](https://github.com/QUAFU-Quantum/quafu-algorithms/blob/v0.1.0.post1/examples/grover_adaptive/page-handoff.md) — Choose the most valuable cargo that fits a weight limit.
- [Quantum kernels](https://github.com/QUAFU-Quantum/quafu-algorithms/blob/v0.1.0.post1/examples/quantum_kernel/page-handoff.md) — Compare exact and sampled kernel values on the two-moons dataset.
- [Variational quantum classifier (VQC)](https://github.com/QUAFU-Quantum/quafu-algorithms/blob/v0.1.0.post1/examples/vqc/page-handoff.md) — Train a classifier on synthetic inspection data and predict the class of a new sample.
- [Quantum circuit Born machine (QCBM)](https://github.com/QUAFU-Quantum/quafu-algorithms/blob/v0.1.0.post1/examples/qcbm/page-handoff.md) — Learn a joint distribution from synthetic rainfall records and sample rainfall at two sites.
- [Maximum likelihood amplitude estimation](https://github.com/QUAFU-Quantum/quafu-algorithms/blob/v0.1.0.post1/examples/amplitude_estimation/page-handoff.md) — Estimate the expected payoff of a European call option before discounting.

[Getting started](https://github.com/QUAFU-Quantum/quafu-algorithms/blob/v0.1.0.post1/docs/getting-started.md) · [API reference](https://github.com/QUAFU-Quantum/quafu-algorithms/blob/v0.1.0.post1/docs/algorithms.md) · [Baihua measurement records](https://github.com/QUAFU-Quantum/quafu-algorithms/blob/v0.1.0.post1/examples/first-batch-baihua-public-records.md) · [All examples](https://github.com/QUAFU-Quantum/quafu-algorithms/tree/v0.1.0.post1/examples)

## Development

From the repository root, install the package and run the tests.

```sh
python -m pip install .
python -m pip check
python -I -B -X utf8 -m unittest discover -s tests
```

To reproduce the documented results, follow the [environment setup instructions](https://github.com/QUAFU-Quantum/quafu-algorithms/blob/v0.1.0.post1/docs/getting-started.md#复现页面输出) for Windows x64 and CPython 3.11.0. The offline checks run the examples and recompute results from recorded counts without submitting new jobs.

## License

QUAFU Algorithms is available under the [MIT License](https://github.com/QUAFU-Quantum/quafu-algorithms/blob/v0.1.0.post1/LICENSE).
