"""Select the simulator or QUAFU for an ordered final-measurement batch."""

from math import isfinite
from numbers import Integral, Real

import numpy as np
from qiskit import QuantumCircuit

from ..adapters.qiskit.circuits import measurement_request
from .local import sample_statevector
from .sampler import sample_quafu


def validate_backend(backend):
    # QRNG consumes replay counts locally before this shared execution path.
    if isinstance(backend, str) and backend.casefold() == "replay":
        raise ValueError("Replay is not a QUAFU target. Use qrng with counts or a dedicated offline estimator")
    # The SDK trims target names. Reject altered names before the SDK can submit them.
    if (not isinstance(backend, str) or not backend or backend != backend.strip()
            or backend in {"all-race", "all-redispatch"}):
        raise ValueError("Choose simulator or one fixed QUAFU backend with no surrounding whitespace")


def _measurement_map(circuit):
    """Return the logical-to-classical map expected for each receipt."""

    if not isinstance(circuit, QuantumCircuit) or circuit.num_parameters:
        raise ValueError("Provide bound Qiskit measurement circuits")
    mapping, written = {}, set()
    for item in circuit.data:
        operation = item.operation.name
        if operation == "measure":
            logical = circuit.find_bit(item.qubits[0]).index
            classical = circuit.find_bit(item.clbits[0]).index
            if logical in mapping or classical in written:
                raise ValueError("Final measurements must map distinct qubits to distinct classical bits")
            mapping[logical] = classical
            written.add(classical)
        elif operation != "barrier" and (mapping or item.clbits or operation == "reset"):
            raise ValueError("Only unitary preparation followed by final measurements is supported")
    if not mapping:
        raise ValueError("The circuit must contain final measurements")
    return mapping


def run_counts(circuits, *, backend="simulator", shots=1024, seed=None, timeout=None, task_name="QUAFU algorithm"):
    """Request shots per circuit and return count tables in input order.

    Count strings have c0 on the right. Local sampling uses seed and returns
    None for the task record. A fixed QUAFU target creates a cloud task with
    a record of the actual shot totals.
    """
    if isinstance(shots, bool) or not isinstance(shots, Integral) or shots <= 0:
        raise ValueError("shots must be a positive integer")
    if timeout is not None and (
        isinstance(timeout, bool) or not isinstance(timeout, Real) or timeout < 0 or not isfinite(timeout)
    ):
        raise ValueError("timeout must be None or a finite nonnegative number of seconds")
    validate_backend(backend)
    ordered = tuple(circuits)
    if not ordered:
        raise ValueError("Provide at least one circuit")
    maps = [_measurement_map(circuit) for circuit in ordered]
    if backend == "simulator":
        rng = np.random.default_rng(seed)
        return tuple(sample_statevector(circuit, mapping, int(shots), rng) for circuit, mapping in zip(ordered, maps)), None

    requests = [measurement_request(circuit, mapping, normalize=True) for circuit, mapping in zip(ordered, maps)]
    record = sample_quafu(requests, backend=backend, shots=int(shots), timeout=timeout, name=task_name)
    groups = record["groups"]
    record["shots_returned_total"] = sum(group["shots_returned"] for group in groups)
    return tuple(group["counts"] for group in groups), record
