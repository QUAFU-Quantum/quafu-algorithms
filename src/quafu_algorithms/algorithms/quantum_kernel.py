"""Public kernel interface for pairing samples and reducing overlap measurements.

The Qiskit implementation provides the feature map and overlap circuit. This
layer chooses exact or sampled execution and places the resulting values in
the original row and column order.
"""

from dataclasses import dataclass
from math import isfinite, pi
from numbers import Integral, Real
from typing import Optional

import numpy as np

from ..execution.backends import run_counts, validate_backend
from ..execution.local import exact_probabilities
from ..implementations.qiskit.quantum_kernel import overlap_circuit, zz_feature_circuit


@dataclass(frozen=True)
class FidelityKernelResult:
    """Kernel matrix and ordered matrix indices for the sampled pairs."""

    kernel_matrix: np.ndarray
    measured_pairs: tuple[tuple[int, int], ...]
    record: Optional[dict] = None


def _feature_angles(samples, bandwidth, name):
    try:
        # Plain asarray exposes the stored value behind a masked feature.
        source = np.ma.asarray(samples)
        if np.ma.is_masked(source) or source.dtype.kind not in "iuf":
            raise ValueError
        values = np.asarray(source, dtype=float)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError(f"{name} must have shape (n, 2) with finite real values and no masked entries") from error
    if values.ndim != 2 or values.shape[1] != 2 or not np.isfinite(values).all():
        raise ValueError(f"{name} must have shape (n, 2) with finite real values")
    with np.errstate(over="ignore", invalid="ignore"):
        # Scale both features before deriving the single-qubit and ZZ angles.
        scaled = bandwidth * values
        interaction = (pi - scaled[:, 0]) * (pi - scaled[:, 1])
        angles = 2 * np.column_stack((scaled, interaction))
    if not np.isfinite(angles).all():
        raise ValueError("encoded phase angles must be finite")
    return values, angles


def fidelity_kernel(
    X_a, X_b, bandwidth=1.0, backend="simulator", shots=None, rng=None, *, timeout=None,
) -> FidelityKernelResult:
    """Return the squared overlaps of rows from X_a and X_b.

    Each argument is a finite real matrix with two features per row. The first
    argument gives the kernel rows and the second gives its columns. bandwidth
    scales the features before the two-layer ZZ map encodes them into states.

    With backend="simulator" and shots=None, return exact overlaps. A positive
    shots value samples locally, with optional rng. Fixed QUAFU targets use
    finite sampling and default to 1024 requested shots. For every measured
    pair, the kernel value is the fraction of actual shots that return 00.

    The result contains the matrix, the positions of the sampled pairs in
    execution order, and a receipt for cloud measurements. Identical rows
    have unit overlap. A self-kernel uses one estimate for both symmetric cells.
    """
    try:
        if isinstance(bandwidth, (bool, np.bool_)) or not isinstance(bandwidth, Real):
            raise ValueError
        bandwidth = float(bandwidth)
        if not isfinite(bandwidth) or bandwidth <= 0:
            raise ValueError
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError("bandwidth must be positive and finite") from error
    validate_backend(backend)
    if shots is not None and (
        isinstance(shots, (bool, np.bool_)) or not isinstance(shots, Integral) or shots < 1
    ):
        raise ValueError("shots must be a positive integer")
    if timeout is not None and (
        isinstance(timeout, (bool, np.bool_)) or not isinstance(timeout, Real)
        or not isfinite(timeout) or timeout < 0
    ):
        raise ValueError("timeout must be None or a finite nonnegative number of seconds")
    if rng is not None and not isinstance(rng, np.random.Generator):
        raise TypeError("rng must be a NumPy Generator")

    first, first_angles = _feature_angles(X_a, bandwidth, "X_a")
    second, second_angles = _feature_angles(X_b, bandwidth, "X_b")
    symmetric = np.array_equal(first, second)
    first_maps = [zz_feature_circuit(row) for row in first_angles]
    second_maps = first_maps if symmetric else [zz_feature_circuit(row) for row in second_angles]
    # Identical input rows already have unit overlap and need no circuit.
    kernel = np.ones((len(first), len(second)))
    pairs = []
    circuits = []

    # Sample each unordered pair once in a self-kernel to preserve exact symmetry.
    for i, first_map in enumerate(first_maps):
        for j in range(i + 1 if symmetric else 0, len(second_maps)):
            if np.array_equal(first[i], second[j]):
                continue
            pairs.append((i, j))
            circuits.append(overlap_circuit(first_map, second_maps[j], f"kernel-{i}-{j}"))

    record = None
    exact = backend == "simulator" and shots is None
    if exact:
        values = [float(np.clip(exact_probabilities(circuit)[0], 0, 1)) for circuit in circuits]
    elif circuits:
        for circuit in circuits:
            circuit.measure_all()
        seed = None
        if backend == "simulator" and rng is not None:
            seed = int(rng.integers(np.iinfo(np.int64).max))
        counts, record = run_counts(
            circuits, backend=backend, shots=1024 if shots is None else int(shots),
            seed=seed, timeout=timeout, task_name="Fidelity kernel",
        )
        # Each device result has its own shot total, which may be below the request.
        values = [row.get("00", 0) / sum(row.values()) for row in counts]
    else:
        values = []

    for (i, j), value in zip(pairs, values):
        kernel[i, j] = value
        if symmetric:
            kernel[j, i] = value

    return FidelityKernelResult(kernel, () if exact else tuple(pairs), record)
