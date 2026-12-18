"""Build Qiskit circuits for the A, Q A, Q² A, … measurement groups.

The caller supplies bound state preparation and the matching Grover iterate.
This builder preserves power order and measures one objective flag per
circuit. Sampling and statistical fitting are handled by the public API.
"""

from numbers import Integral

from qiskit import QuantumCircuit

from ._unitary import is_bound_unitary_circuit


def _validate_unitary_circuit(circuit, label):
    if not is_bound_unitary_circuit(circuit):
        raise ValueError(f"{label} must be a bound circuit with only unitary gates or barriers")


def amplification_circuits(state_preparation, grover_operator, objective_qubit, powers):
    """Return one measured circuit per supplied power in input order."""
    _validate_unitary_circuit(state_preparation, "state_preparation")
    width = state_preparation.num_qubits
    if (
        isinstance(objective_qubit, bool) or not isinstance(objective_qubit, Integral)
        or not 0 <= objective_qubit < width
    ):
        raise ValueError("objective_qubit must be an index in the state preparation circuit")
    objective_qubit = int(objective_qubit)
    if grover_operator is not None or any(powers):
        _validate_unitary_circuit(grover_operator, "grover_operator")
        if grover_operator.num_qubits != width:
            raise ValueError("state_preparation and grover_operator must have the same width")

    circuits = []
    for power in powers:
        circuit = QuantumCircuit(width, 1)
        circuit.compose(state_preparation, inplace=True)
        for _ in range(power):
            circuit.compose(grover_operator, inplace=True)
        # Keep the objective flag in c[0] even when its logical qubit index changes.
        circuit.measure(objective_qubit, 0)
        circuits.append(circuit)
    return circuits
