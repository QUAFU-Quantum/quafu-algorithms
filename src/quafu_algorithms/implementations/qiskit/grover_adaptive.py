"""Build Qiskit circuits for the basis indices selected by the search controller."""

from qiskit import QuantumCircuit, transpile


def _phase_on_ones(circuit: QuantumCircuit, width: int) -> None:
    if width == 1:
        circuit.z(0)
        return
    target = width - 1
    # H turns the controlled bit flip into a phase flip on the all-ones state.
    circuit.h(target)
    circuit.mcx(list(range(target)), target)
    circuit.h(target)


def grover_circuit(width: int, marked, iterations: int) -> QuantumCircuit:
    """Amplify the supplied integer basis indices and measure q[i] into c[i]."""
    circuit = QuantumCircuit(width, width, name="grover")
    qubits = range(width)
    circuit.h(qubits)
    for _ in range(iterations):
        for index in marked:
            # Toggle the zero bits so the all-ones phase flip marks this index only.
            zero_bits = [bit for bit in qubits if not index & (1 << bit)]
            if zero_bits:
                circuit.x(zero_bits)
            _phase_on_ones(circuit, width)
            if zero_bits:
                circuit.x(zero_bits)

        # Conjugation by X and H gives the uniform-state reflection up to global phase.
        circuit.h(qubits)
        circuit.x(qubits)
        _phase_on_ones(circuit, width)
        circuit.x(qubits)
        circuit.h(qubits)

    circuit.measure(qubits, qubits)
    # Lower multi-controlled gates to a basis that can be exported as OpenQASM 2.
    return transpile(circuit, basis_gates=["h", "x", "rz", "cx"], optimization_level=0)
