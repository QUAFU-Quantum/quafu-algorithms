"""Compute bound-circuit statevectors and emulate their final measurements."""

from qiskit.quantum_info import SparsePauliOp, Statevector

from .estimator import sum_expectation_terms


def exact_expectation(circuit, operator) -> float:
    """Return the real expectation of a Hermitian operator on the prepared state."""

    state = Statevector(circuit)
    if not isinstance(operator, SparsePauliOp):
        return float(state.expectation_value(operator).real)

    # A Pauli expectation is bounded by one, including when the state has roundoff.
    return sum_expectation_terms(
        float(coefficient.real) * min(max(float(state.expectation_value(pauli).real), -1.0), 1.0)
        for pauli, coefficient in zip(operator.paulis, operator.coeffs)
    )


def exact_probabilities(circuit):
    """Computational-basis probabilities in Qiskit's integer-index order."""
    return Statevector.from_instruction(circuit).probabilities()


def sample_statevector(circuit, mapping, shots, rng):
    """Sample a final measurement map, leaving unmeasured classical bits at zero."""
    # Ordering qubits by destination cbit aligns the marginal with packed classical outcomes.
    pairs = sorted(mapping.items(), key=lambda pair: pair[1])
    state = Statevector.from_instruction(circuit.remove_final_measurements(inplace=False))
    probabilities = state.probabilities([qubit for qubit, _ in pairs])
    counts = {}
    draws = rng.multinomial(shots, probabilities / probabilities.sum())
    for compact, count in enumerate(draws):
        if count:
            # Expand measured bits to their original register positions, including gaps.
            full = sum(((compact >> index) & 1) << bit for index, (_, bit) in enumerate(pairs))
            counts[format(full, f"0{circuit.num_clbits}b")] = int(count)
    return counts
