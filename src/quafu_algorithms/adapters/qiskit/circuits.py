"""Translate a bound Qiskit circuit to the shared OpenQASM request."""

import re

from qiskit import QuantumCircuit, qasm2, transpile
from qiskit.circuit import Barrier, Gate, library
from qiskit.circuit.library import get_standard_gate_name_mapping
from qiskit.exceptions import QiskitError
from qiskit.quantum_info import Operator

from ...execution.protocols import CircuitRequest


# Include qelib1 aliases such as c3x as well as Qiskit's native basis names.
_STANDARD_CLASSES = {gate.name: gate.constructor for gate in qasm2.LEGACY_CUSTOM_INSTRUCTIONS}
_STANDARD_CLASSES.update({name: gate.base_class for name, gate in get_standard_gate_name_mapping().items()})
_STANDARD_CLASSES["barrier"] = Barrier

# These Qiskit gates already have exact decompositions, including at large widths.
_EXACT_MATRIX_GATES = {
    library.HamiltonianGate, library.PauliGate, library.QFTGate, library.UnitaryGate,
    getattr(library, "PauliProductRotationGate", None),
}
_MAX_MATRIX_QUBITS = 4


def _matrix_replacement(operation):
    """Use the simulator's matrix if the exported definition would change it."""
    matrix_method = getattr(operation, "to_matrix", None)
    if matrix_method is None or type(operation) in _EXACT_MATRIX_GATES:
        return None
    # The default Gate.to_matrix only delegates to __array__. Pure composites
    # can be checked recursively without allocating a 4**width matrix.
    if getattr(matrix_method, "__func__", None) is Gate.to_matrix and not hasattr(operation, "__array__"):
        return None
    if operation.num_qubits > _MAX_MATRIX_QUBITS:
        raise ValueError(
            f"Cannot verify gate {operation.name!r} for OpenQASM 2 beyond {_MAX_MATRIX_QUBITS} qubits"
        )

    try:
        matrix = matrix_method()
    except QiskitError:
        # Statevector also falls back to the definition in this case.
        return None
    if matrix is None:
        return None
    expected = Operator(matrix)
    if expected.num_qubits != operation.num_qubits:
        raise ValueError(f"Matrix dimensions do not match gate {operation.name!r}")
    definition = operation.definition
    if definition is not None and definition.num_qubits == operation.num_qubits:
        if expected.equiv(Operator(definition), rtol=0, atol=1e-12):
            return None

    # PauliEvolutionGate, for example, can have an approximate product-formula
    # definition. Use UnitaryGate's checked synthesis for this gate alone.
    try:
        lowered = _lower_to_qasm2_basis(library.UnitaryGate(matrix).definition)
        exported = Operator(qasm2.loads(qasm2.dumps(lowered)))
    except (QiskitError, ValueError) as error:
        raise ValueError(f"Cannot export gate {operation.name!r} to OpenQASM 2") from error
    if not expected.equiv(exported, rtol=0, atol=1e-10):
        raise ValueError(f"OpenQASM 2 decomposition changed the matrix of gate {operation.name!r}")
    return lowered


def _expand_gate_conflicts(circuit):
    """Inline gates whose name or definition would change their semantics."""
    replacements = {}
    for index, item in enumerate(circuit.data):
        operation = item.operation
        standard = _STANDARD_CLASSES.get(operation.name)
        # PermutationGate has no definition, but Qiskit can synthesize it directly.
        if operation.base_class is standard or type(operation) is library.PermutationGate:
            continue
        replacement = _matrix_replacement(operation)
        if replacement is not None:
            replacements[index] = replacement
            continue
        definition = operation.definition
        if definition is None:
            raise ValueError(f"Custom gate {operation.name!r} has no usable matrix or definition")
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
    if re.search(r"(?m)^\s*opaque\s", submitted):
        raise ValueError("Cannot submit OpenQASM 2 with an opaque gate")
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
