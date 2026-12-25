"""Prepare VQE inputs, minimize exact local energy and evaluate device receipts.

Statevector fitting uses a sparse Pauli operator. Fixed-angle device execution
uses grouped measurements and delegates task operations to the shared sampler.
"""

import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit import Barrier, Delay, Gate
from qiskit.quantum_info import SparsePauliOp
from scipy.optimize import minimize

from ...adapters.qiskit.circuits import measurement_request
from ...exceptions import AlgorithmExecutionError, VQEExecutionError
from ...execution.local import exact_expectation
from ...execution.sampler import sample_quafu
from ...results import VQEResult
from .vqe_measurements import energy_from_counts, measurement_circuits, measurement_groups


def _is_state_preparation(circuit):
    if circuit.num_clbits:
        return False
    for item in circuit.data:
        operation = item.operation
        if operation.name in {"measure", "reset"}:
            return False
        # Composite Instructions can hide a reset even when their own width is purely quantum.
        definition = operation.definition
        if definition is not None:
            if not _is_state_preparation(definition):
                return False
        elif not isinstance(operation, (Gate, Barrier, Delay)):
            return False
    return True


def _contains_delay(circuit):
    for item in circuit.data:
        operation = item.operation
        if isinstance(operation, Delay):
            return True
        definition = operation.definition
        if definition is not None and _contains_delay(definition):
            return True
    return False


def prepare(hamiltonian, ansatz, initial, *, fixed):
    """Check the ansatz width and normalize one angle per Qiskit parameter."""
    groups = measurement_groups(hamiltonian)
    if not isinstance(ansatz, QuantumCircuit) or ansatz.num_qubits != len(next(iter(hamiltonian))):
        raise ValueError("Provide a Qiskit circuit with the same number of qubits as the Hamiltonian")
    if not _is_state_preparation(ansatz):
        raise ValueError("The ansatz must prepare a state using unitary gates, without classical bits, measurement, or reset")
    if initial is None:
        if fixed and ansatz.num_parameters:
            raise ValueError("Fixed-parameter evaluation requires initial for a parameterized ansatz")
        initial = np.zeros(ansatz.num_parameters)
    # Plain asarray exposes the hidden angle stored behind a missing value.
    values = np.ma.asarray(initial)
    if np.ma.is_masked(values):
        raise ValueError("initial must not contain masked angles")
    values = np.asarray(values)
    if values.shape != (ansatz.num_parameters,) or values.dtype.kind not in "iuf" or not np.all(np.isfinite(values)):
        raise ValueError("Provide one finite real angle for each ansatz parameter")
    return groups, tuple(map(float, values))


def evaluate_local(hamiltonian, ansatz, theta, groups, *, max_rounds):
    """Evaluate one state or optimize its exact expectation with COBYLA."""
    operator = SparsePauliOp.from_list(list(hamiltonian.items()))

    def energy_at(angles):
        return exact_expectation(ansatz.assign_parameters(angles), operator)

    # Fixed angles and parameter-free circuits each need one expectation evaluation.
    if max_rounds == 0 or not theta:
        bound = ansatz.assign_parameters(theta)
        return VQEResult(exact_expectation(bound, operator), theta, bound, len(groups), 1, None, "Fixed angles evaluated")

    if max_rounds < len(theta) + 2:
        raise ValueError("COBYLA requires at least num_parameters + 2 evaluations")
    result = minimize(energy_at, theta, method="COBYLA", options={"maxiter": int(max_rounds), "tol": 1e-8})
    optimized = tuple(map(float, result.x))
    return VQEResult(
        float(result.fun), optimized, ansatz.assign_parameters(optimized), len(groups),
        int(result.nfev), bool(result.success), str(result.message),
    )


def evaluate_baihua(hamiltonian, circuit, theta, groups, *, shots, timeout, job_id=None):
    """Gather an ordered set of measurement counts at fixed angles."""
    if not groups:
        energy = float(hamiltonian["I" * circuit.num_qubits])
        return VQEResult(energy, theta, circuit, 0, 1, None, "Constant Hamiltonian needs no measurement")

    # Qiskit's OpenQASM 2 export drops Delay's time unit, including in subcircuits.
    if _contains_delay(circuit):
        raise ValueError("Baihua VQE cannot serialize Delay instructions with their time units in OpenQASM 2")

    # Keep the logical bit mapping explicit so the sampler can verify the receipt.
    mapping = {qubit: qubit for qubit in range(circuit.num_qubits)}
    requests = [
        measurement_request(measured, mapping, normalize=True)
        for measured in measurement_circuits(circuit, groups)
    ]
    try:
        record = sample_quafu(
            requests, backend="Baihua", shots=shots, timeout=timeout, name="VQE fixed parameters", job_id=job_id,
        )
    except AlgorithmExecutionError as error:
        raise VQEExecutionError(error.detail, error.record) from (error.__cause__ or error)

    # The shared sampler checks order. Attach the Pauli labels needed for energy reduction.
    for group, (basis, labels) in zip(record["groups"], groups.items()):
        group.update(basis=basis, labels=labels)
    try:
        energy = energy_from_counts(hamiltonian, record["groups"])
    except ValueError as error:
        raise VQEExecutionError(str(error), record) from error
    record["shots_returned_total"] = sum(group["shots_returned"] for group in record["groups"])
    record["readout_mitigation"] = False
    return VQEResult(energy, theta, circuit, len(requests), 1, None, "Fixed-parameter Baihua estimate", record)
