"""Translate a bound Qiskit circuit to the shared OpenQASM request."""

import re

from qiskit import QuantumCircuit, qasm2, transpile
from qiskit.circuit import Barrier, Gate
from qiskit.circuit.library import get_standard_gate_name_mapping
from qiskit.exceptions import QiskitError
from qiskit.quantum_info import Operator

from ...execution.protocols import CircuitRequest


# Include qelib1 aliases such as c3x as well as Qiskit's native basis names.
_STANDARD_CLASSES = {gate.name: gate.constructor for gate in qasm2.LEGACY_CUSTOM_INSTRUCTIONS}
_STANDARD_CLASSES.update({name: gate.base_class for name, gate in get_standard_gate_name_mapping().items()})
_STANDARD_CLASSES["barrier"] = Barrier


def _expand_gate_conflicts(circuit):
    """Inline custom gates that would be interpreted by name instead of definition."""
    replacements = {}
    for index, item in enumerate(circuit.data):
        operation = item.operation
        standard = _STANDARD_CLASSES.get(operation.name)
        if operation.base_class is standard:
            continue
        definition = operation.definition
        if definition is None:
            if standard is not None:
                raise ValueError(f"Custom gate {operation.name!r} shadows a standard name without a definition")
            continue
        expanded = _expand_gate_conflicts(definition)
        # Expand parent layers too when a nested definition has changed.
        if standard is not None or expanded is not definition:
            replacements[index] = expanded

    if not replacements:
        return circuit
    resolved = circuit.copy_empty_like()
    for index, item in enumerate(circuit.data):
        if index in replacements:
            resolved.compose(replacements[index], qubits=item.qubits, clbits=item.clbits, inplace=True)
        else:
            resolved.append(item)
    return resolved


def _lower_to_qasm2_basis(circuit):
    return transpile(circuit, basis_gates=["u3", "cx"], optimization_level=0, seed_transpiler=0)


def measurement_request(circuit: QuantumCircuit, expected_measurements, *, normalize=False) -> CircuitRequest:
    """Attach the readout map and optionally lower gates for strict OpenQASM 2.

    Keep an already valid serialization so the platform can compile the original gates.
    """

    # Both the exporter and the fallback transpiler trust standard gate names.
    circuit = _expand_gate_conflicts(circuit)
    try:
        submitted = qasm2.dumps(circuit)
        if normalize:
            qasm2.loads(submitted)
    except (qasm2.QASM2ExportError, qasm2.QASM2ParseError):
        if not normalize:
            raise
        # Bound composite instructions can use gates outside qelib1.
        submitted = qasm2.dumps(_lower_to_qasm2_basis(circuit))
        qasm2.loads(submitted)
    return CircuitRequest(submitted, circuit.name, circuit.num_clbits, expected_measurements)


def _resolve_declared_gates(circuit, declared, standard_gates):
    resolved = circuit.copy_empty_like()
    for instruction in circuit.data:
        operation = instruction.operation
        if operation.name not in declared:
            resolved.append(instruction)
            continue

        if operation.definition is None:
            raise qasm2.QASM2ParseError("Cannot compare a submitted opaque gate")
        definition = _resolve_declared_gates(operation.definition, declared, standard_gates)
        standard = standard_gates.get(operation.name)
        if (
            isinstance(standard, Gate)
            and standard.num_qubits == operation.num_qubits
            and len(standard.params) == len(operation.params)
        ):
            # Keep the standard translation for equivalent historical exports.
            # The transpiler otherwise trusts the gate name without checking its body.
            canonical = standard.base_class(*operation.params)
            if Operator(definition).equiv(Operator(canonical), rtol=0.0, atol=1e-12):
                resolved.append(canonical, instruction.qubits, instruction.clbits)
                continue
        resolved.compose(definition, qubits=instruction.qubits, clbits=instruction.clbits, inplace=True)
    return resolved


def _measurement_program(qasm):
    source = re.sub(r'//[^\r\n]*|"[^"\r\n]*"', " ", qasm)
    declared = set(re.findall(r"\b(?:gate|opaque)\s+([A-Za-z_][A-Za-z0-9_]*)", source))
    try:
        circuit = qasm2.loads(qasm, include_path=())
    except qasm2.QASM2ParseError:
        # Older submissions used Qiskit's extensions to qelib1 without declaring them.
        # A legacy constructor must never override a declaration in the submitted program.
        legacy = tuple(gate for gate in qasm2.LEGACY_CUSTOM_INSTRUCTIONS if gate.name not in declared)
        circuit = qasm2.loads(qasm, include_path=(), custom_instructions=legacy)
    if declared:
        circuit = _resolve_declared_gates(circuit, declared, get_standard_gate_name_mapping())
    circuit = _lower_to_qasm2_basis(circuit)
    instructions = tuple(
        (
            item.operation.name,
            tuple(item.operation.params),
            tuple(circuit.find_bit(bit).index for bit in item.qubits),
            tuple(circuit.find_bit(bit).index for bit in item.clbits),
        )
        for item in circuit.data
    )
    return circuit.num_qubits, circuit.num_clbits, instructions


def submitted_circuit_matches(submitted, expected: str) -> bool:
    """Compare measured programs without depending on QASM formatting or generated gate names."""
    if not isinstance(submitted, str) or not submitted.strip():
        return False
    if submitted.strip() == expected.strip():
        return True
    try:
        return _measurement_program(submitted) == _measurement_program(expected)
    except QiskitError:
        return False
