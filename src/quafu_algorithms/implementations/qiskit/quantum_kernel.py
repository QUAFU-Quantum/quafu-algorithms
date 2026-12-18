"""Construct the two-feature ZZ map and compute-uncompute overlap circuits."""

from qiskit import QuantumCircuit


def zz_feature_circuit(angles) -> QuantumCircuit:
    """Encode one sample from its two single-qubit angles and one ZZ angle."""
    first, second, interaction = angles
    circuit = QuantumCircuit(2)
    for _ in range(2):
        circuit.h([0, 1])
        circuit.rz(first, 0)
        circuit.rz(second, 1)
        # The CX pair conjugates the single-qubit rotation into a ZZ rotation.
        circuit.cx(0, 1)
        circuit.rz(interaction, 1)
        circuit.cx(0, 1)
    return circuit


def overlap_circuit(first: QuantumCircuit, second: QuantumCircuit, name: str) -> QuantumCircuit:
    """Make the unmeasured overlap circuit for two already encoded samples."""
    # Applying the inverse of the second map makes the all-zero amplitude the state overlap.
    circuit = first.compose(second.inverse())
    circuit.name = name
    return circuit
