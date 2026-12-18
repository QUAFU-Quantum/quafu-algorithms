"""Build the measured two-qubit Qiskit circuit used by the Deutsch API.

The builder accepts a two-entry truth table or a caller-supplied reversible
oracle. It returns a circuit with input q[0] measured into c[0].
"""

from numbers import Integral

from qiskit import QuantumCircuit
from qiskit.exceptions import QiskitError
from qiskit.quantum_info import Operator

from ._unitary import is_bound_unitary_circuit


def _truth_table_oracle(f0, f1):
    # A one-bit truth table has the form f(x) = f(0) XOR x * (f(0) XOR f(1)).
    oracle = QuantumCircuit(2)
    if f0:
        oracle.x(1)
    if f0 != f1:
        oracle.cx(0, 1)
    return oracle


def _is_boolean_xor_oracle(oracle):
    try:
        operator = Operator(oracle)
    except QiskitError:
        return False
    # With one input bit there are four possible XOR maps. Global phase
    # leaves the measured probabilities unchanged and is allowed.
    return any(
        operator.equiv(Operator(_truth_table_oracle(f0, f1)), rtol=0.0, atol=1e-9)
        for f0, f1 in ((0, 0), (0, 1), (1, 0), (1, 1))
    )


def deutsch_circuit(f0, f1):
    """Embed a Boolean oracle in a phase-kickback circuit for one-bit readout."""
    if isinstance(f0, QuantumCircuit):
        if f1 is not None:
            raise ValueError("f1 must be omitted when an oracle circuit is given")
        oracle = f0
        if oracle.num_qubits != 2 or not is_bound_unitary_circuit(oracle):
            raise ValueError("The oracle must be a bound two-qubit circuit with only unitary gates or barriers")
        if not _is_boolean_xor_oracle(oracle):
            raise ValueError("The oracle must implement the Boolean XOR map with input q[0] and target q[1]")
    else:
        if any(not isinstance(value, Integral) or value not in (0, 1) for value in (f0, f1)):
            raise ValueError("Supply two Boolean truth-table values or a two-qubit oracle")
        oracle = _truth_table_oracle(f0, f1)

    circuit = QuantumCircuit(2, 1)
    # Prepare the target in |-> so the oracle transfers (-1)**f(x) to the input.
    circuit.x(1)
    circuit.h([0, 1])
    circuit.compose(oracle, inplace=True)
    circuit.h(0)
    circuit.measure(0, 0)
    return circuit
