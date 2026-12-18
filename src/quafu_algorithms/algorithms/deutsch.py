"""Public Deutsch API, from a Boolean oracle to a classification and counts.

The Qiskit implementation builds the circuit. The shared sampler executes it
and returns one measured input bit per shot for classification here.
"""

from dataclasses import dataclass
from typing import Optional, Union

from qiskit import QuantumCircuit

from ..execution.backends import run_counts
from ..implementations.qiskit.deutsch import deutsch_circuit


@dataclass(frozen=True)
class DeutschResult:
    """Classification, raw one-bit counts, actual shot total, and execution record."""

    classification: str
    counts: dict[str, int]
    shots: int
    backend: str
    record: Optional[dict]


def deutsch(
    f0: Union[int, QuantumCircuit],
    f1: Optional[int] = None,
    *,
    backend: str = "simulator",
    shots: int = 1024,
    seed: Optional[int] = None,
    timeout: Optional[float] = None,
) -> DeutschResult:
    """Classify the Boolean function as constant, balanced, or inconclusive.

    Pass the truth-table values f0 and f1 as 0 or 1. To supply an oracle directly,
    pass a bound two-qubit circuit as f0 and omit f1. The circuit must implement
    |x,y> -> |x,y XOR f(x)> with input q[0] and target q[1]. The supplied
    circuit is checked up to global phase. Barriers and bound unitary
    subcircuit instructions are permitted.

    Choose the local simulator or a fixed QUAFU target via backend. The shots
    argument requests a sample count, seed controls local sampling, and
    timeout is the cloud wait limit in seconds. The result gives the counts,
    actual shot total, and a cloud record when available. A majority of
    outcomes '0' indicates constant and '1' indicates balanced. A tie gives
    inconclusive, and noise can affect the majority decision.
    """
    circuit = deutsch_circuit(f0, f1)
    (sample,), record = run_counts(
        [circuit], backend=backend, shots=shots, seed=seed, timeout=timeout, task_name="QUAFU Deutsch",
    )
    # Use the returned counts for the majority and the actual shot total.
    zeroes, ones = sample.get("0", 0), sample.get("1", 0)
    if zeroes == ones:
        classification = "inconclusive"
    else:
        classification = "constant" if zeroes > ones else "balanced"
    return DeutschResult(classification, dict(sample), zeroes + ones, backend, record)
