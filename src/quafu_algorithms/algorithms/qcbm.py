"""Public QCBM API for fitting and sampling a computational-basis distribution.

This module validates target probabilities and stores fitted conditional
rotation angles. The Qiskit implementation fits the circuit. The shared sampler
returns finite counts, which this module compares with the ideal distribution.
"""

from collections.abc import Mapping, Set
from dataclasses import dataclass
from math import fsum, isfinite
from numbers import Integral, Real
from typing import Optional, Union

import numpy as np
from qiskit import QuantumCircuit

from ..execution.backends import run_counts
from ..implementations.qiskit.qcbm import born_circuit, born_probabilities, train_born_machine


def _values(values):
    if isinstance(values, (Mapping, Set)):
        raise ValueError("Provide probabilities or angles as an ordered sequence")
    try:
        result = tuple(values)
    except TypeError as error:
        raise ValueError("Provide a sequence of finite real numbers") from error
    if any(not isinstance(value, Real) or not isfinite(value) for value in result):
        raise ValueError("Provide a sequence of finite real numbers")
    return result


def _width(outcome_count):
    if outcome_count < 2 or outcome_count & (outcome_count - 1):
        raise ValueError("The distribution must have 2**n outcomes for n >= 1")
    return outcome_count.bit_length() - 1


def _distribution(probabilities, width):
    return {
        format(index, f"0{width}b"): float(value)
        for index, value in enumerate(probabilities)
    }


@dataclass(frozen=True)
class QCBMModel:
    """Angles of a conditional RY tree, ordered by level then binary prefix."""

    angles: tuple[float, ...]

    def __post_init__(self):
        object.__setattr__(self, "angles", tuple(map(float, _values(self.angles))))
        # The complete binary tree has one trainable angle per internal node.
        _width(len(self.angles) + 1)

    @property
    def n_qubits(self) -> int:
        return _width(len(self.angles) + 1)


@dataclass(frozen=True)
class QCBMTrainingResult:
    """Fitted model, ideal probability table and optimization statistics."""

    model: QCBMModel
    probabilities: dict[str, float]
    loss: float
    evaluations: int


@dataclass(frozen=True)
class QCBMSamplingResult:
    """Ideal probabilities and observed counts for the same fitted circuit."""

    probabilities: dict[str, float]
    counts: dict[str, int]
    frequencies: dict[str, float]
    tvd: float
    circuit: QuantumCircuit
    record: Optional[dict]

    @property
    def shots_returned(self) -> int:
        return sum(self.counts.values())


def qcbm(
    data,
    *,
    mode: str,
    backend: str = "simulator",
    max_rounds: int = 200,
    shots: int = 1024,
    seed: Optional[int] = None,
    timeout: Optional[float] = None,
) -> Union[QCBMTrainingResult, QCBMSamplingResult]:
    """Fit a distribution or sample from a previously fitted QCBMModel.

    In train mode, give 2**n target probabilities in binary basis order that
    sum to one. Sums within input rounding tolerance are normalized. Local
    fitting uses exact probabilities and up to max_rounds optimizer iterations.
    Read the model, its 2**n - 1 conditional rotation angles, fitted
    probabilities and optimizer statistics from the result. Leave shots, seed
    and timeout at their defaults during training.

    In sample mode, provide the fitted model as data and leave max_rounds at
    its default. Set shots for the requested count and seed for reproducible
    local sampling. A device backend submits a new task
    and returns its receipt in record. The highest-index qubit is the most
    significant printed bit. Frequencies divide by the actual returned count,
    and TVD compares them with the same circuit's exact distribution.
    """
    if mode == "train":
        if backend != "simulator":
            raise ValueError("Training uses local exact probabilities")
        if not isinstance(shots, Integral) or shots != 1024 or seed is not None or timeout is not None:
            raise ValueError("shots, seed and timeout are sampling-only options")
        if isinstance(max_rounds, bool) or not isinstance(max_rounds, Integral) or max_rounds < 1:
            raise ValueError("max_rounds must be a positive integer")
        values = _values(data)
        target = np.asarray(values, dtype=float)
        width = _width(len(target))
        # Conversion to float64 preserves input rounding from lower-precision NumPy values.
        input_roundoff = fsum(
            abs(float(value)) * np.finfo(type(value)).eps
            for value in values if isinstance(value, np.floating)
        )
        total = target.sum()
        if np.any(target < 0) or not np.isclose(total, 1, rtol=0, atol=max(1e-10, input_roundoff)):
            raise ValueError("Target probabilities must be nonnegative and sum to one")
        target /= total
        angles, loss, evaluations = train_born_machine(target, width, max_rounds=int(max_rounds))
        model = QCBMModel(angles)
        probabilities = _distribution(born_probabilities(born_circuit(width, model.angles)), width)
        return QCBMTrainingResult(model, probabilities, loss, evaluations)

    if mode != "sample":
        raise ValueError("mode must be 'train' or 'sample'")
    if not isinstance(data, QCBMModel):
        raise ValueError("Sampling requires a trained QCBMModel")
    if not isinstance(max_rounds, Integral) or max_rounds != 200:
        raise ValueError("max_rounds is a training-only option")
    width = data.n_qubits
    probabilities = _distribution(born_probabilities(born_circuit(width, data.angles)), width)
    circuit = born_circuit(width, data.angles, measure=True)
    (raw_counts,), record = run_counts(
        [circuit], backend=backend, shots=shots, seed=seed, timeout=timeout,
        task_name="QUAFU QCBM sampling",
    )
    # Restore unobserved outcomes with zero counts in the ideal distribution's order.
    counts = {bits: raw_counts.get(bits, 0) for bits in probabilities}
    # Normalize by actual measurements because the returned count can be lower than shots.
    returned = sum(counts.values())
    frequencies = {bits: count / returned for bits, count in counts.items()}
    # Compare the measured distribution with the ideal circuit at these same angles.
    tvd = fsum(abs(frequencies[bits] - probability) for bits, probability in probabilities.items()) / 2
    return QCBMSamplingResult(probabilities, counts, frequencies, tvd, circuit, record)
