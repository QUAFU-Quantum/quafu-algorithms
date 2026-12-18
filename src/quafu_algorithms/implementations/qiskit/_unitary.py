"""Recognize bound circuit inputs built from unitary gates and barriers."""

from qiskit import QuantumCircuit
from qiskit.circuit import Barrier, Gate


def is_bound_unitary_circuit(circuit):
    if (
        not isinstance(circuit, QuantumCircuit)
        or not circuit.num_qubits
        or circuit.num_clbits
        or circuit.num_parameters
    ):
        return False
    for item in circuit.data:
        operation = item.operation
        if isinstance(operation, Barrier):
            continue
        if operation.name in {"measure", "reset"} or operation.num_clbits:
            return False
        # A Qiskit subcircuit made with to_instruction() can contain either
        # valid gates or hidden nonunitary instructions. Check its definition.
        definition = getattr(operation, "definition", None)
        if definition is not None:
            if not is_bound_unitary_circuit(definition):
                return False
        elif not isinstance(operation, Gate):
            return False
    return True
