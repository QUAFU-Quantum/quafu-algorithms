"""Convert Pauli terms into a reproducible measurement plan and recover energy from counts.

Both live VQE and historical replay use these conventions for measurement
order, logical bit order and normalization.
"""

from collections.abc import Mapping, Sequence
from math import isfinite, pi
from numbers import Real

from qiskit import QuantumCircuit

from ...execution.estimator import sum_expectation_terms, z_parity_sum
from ...execution.sampler import counted_shots


def validate_terms(terms: Mapping[str, float]) -> int:
    """Validate a nonempty Hamiltonian and return its common Pauli width."""
    if not isinstance(terms, Mapping) or not terms:
        raise ValueError("Provide a nonempty mapping from Pauli labels to coefficients")
    if any(not isinstance(label, str) or not label or set(label) - set("IXYZ") for label in terms):
        raise ValueError("Pauli labels must be nonempty strings using I, X, Y, or Z")
    width = len(next(iter(terms)))
    if any(len(label) != width for label in terms):
        raise ValueError("Pauli labels must use I, X, Y, Z and have one common nonzero width")
    if any(isinstance(value, bool) or not isinstance(value, Real) or not isfinite(value) for value in terms.values()):
        raise ValueError("Pauli coefficients must be finite real numbers")
    return width


def measurement_groups(terms: Mapping[str, float]) -> dict[str, list[str]]:
    """Greedily group qubit-wise commuting nonconstant terms in deterministic order."""
    width = validate_terms(terms)
    groups: list[tuple[list[str], list[str]]] = []
    for label in sorted(terms, key=lambda key: (key.count("I"), key)):
        if label == "I" * width:
            continue
        for basis, labels in groups:
            # Terms share a measurement when their non-identity axes agree qubit by qubit.
            if all(a == b or a == "I" or b == "I" for a, b in zip(basis, label)):
                basis[:] = [b if a == "I" else a for a, b in zip(basis, label)]
                labels.append(label)
                break
        else:
            groups.append((list(label), [label]))
    # Use the unrotated Z readout on any qubit unused by a group.
    return {"".join(basis).replace("I", "Z"): labels for basis, labels in groups}


def measurement_circuits(bound: QuantumCircuit, groups: Mapping[str, list[str]]) -> list[QuantumCircuit]:
    """Append the group basis rotations and map q[i] to c[i]."""
    width = bound.num_qubits
    circuits = []
    for index, basis in enumerate(groups):
        circuit = QuantumCircuit(width, width, name=f"g{index:02d}-{basis}")
        circuit.compose(bound, inplace=True)
        # Pauli strings print q[0] on the right, while circuit indices start at q[0].
        for qubit, axis in enumerate(reversed(basis)):
            if axis == "X":
                circuit.h(qubit)
            elif axis == "Y":
                # This rotates a Y measurement into a Z measurement.
                circuit.rx(pi / 2, qubit)
        circuit.measure(range(width), range(width))
        circuits.append(circuit)
    return circuits


def energy_from_counts(terms: Mapping[str, float], groups: Sequence[dict]) -> float:
    """Recover raw energy from one count table per QWC group, using actual shot totals."""
    width = validate_terms(terms)
    expected = measurement_groups(terms)
    if [group["basis"] for group in groups] != list(expected):
        raise ValueError("The measured bases are incomplete or out of order")
    # The all-identity term contributes its coefficient with no sampling variance.
    contributions = [float(terms.get("I" * width, 0.0))]
    for group in groups:
        basis = group["basis"]
        counts = group["counts"]
        if group["labels"] != expected[basis]:
            raise ValueError(f"Measurement labels do not match group {basis}")
        try:
            total = counted_shots(counts, width, group["shots_returned"], group["bit_order"])
        except ValueError as error:
            raise ValueError(f"{error} for group {basis}") from error
        for label in group["labels"]:
            # After the basis rotations, even parity gives +1 and odd parity gives -1.
            active = [index for index, pauli in enumerate(reversed(label)) if pauli != "I"]
            weighted_sum = z_parity_sum(counts, active, width)
            contributions.append(float(terms[label]) * (weighted_sum / total))
    return sum_expectation_terms(contributions)
