"""Construct conditional RY circuits and fit them against a target distribution.

Each tree level uses the higher-index qubits to select a rotation on the next
qubit. Exact local probabilities feed the likelihood optimizer, which returns
angles, the fitted loss and the evaluation count to the public QCBM wrapper.
"""

from math import atan2, cos, pi, sin

import numpy as np
from qiskit import ClassicalRegister, QuantumCircuit
from qiskit.circuit.library import UCRYGate
from scipy.optimize import minimize

from ...execution.local import exact_probabilities


def born_circuit(width, angles, *, measure=False):
    """Apply RY conditioned on the more significant bits at each tree level."""
    circuit = QuantumCircuit(width)
    for target in reversed(range(width)):
        conditions = 1 << (width - 1 - target)
        # A level with k possible control prefixes follows the k - 1 earlier angles.
        row = angles[conditions - 1 : 2 * conditions - 1]
        if any(abs(angle) > 4 * pi for angle in row):
            # Recover an equivalent RY from its matrix entries before combining
            # angles. A modulo using a rounded pi is inaccurate for huge inputs.
            row = [2 * atan2(sin(angle / 2), cos(angle / 2)) for angle in row]
        if conditions == 1:
            circuit.ry(row[0], target)
        elif conditions == 2:
            first, second = row
            control = target + 1
            # The two CX gates turn the signed half-rotations into a controlled difference.
            half_delta = (second - first) / 2
            # Keep the two-qubit circuit used in the archived comparison.
            circuit.ry(first, target)
            circuit.ry(half_delta, target)
            circuit.cx(control, target)
            circuit.ry(-half_delta, target)
            circuit.cx(control, target)
        else:
            # The definition uses RY and CX, with controls in increasing bit order.
            circuit.compose(UCRYGate(list(row)).definition, list(range(target, width)), inplace=True)
    if measure:
        circuit.add_register(ClassicalRegister(width, "c"))
        # Preserve basis ordering in count keys by measuring q[i] into c[i].
        circuit.measure(range(width), range(width))
    return circuit


def born_probabilities(circuit):
    probabilities = exact_probabilities(circuit)
    return probabilities / probabilities.sum()


def train_born_machine(target, width, *, max_rounds):
    """Fit angles by minimizing the target-weighted negative log likelihood."""

    def loss(angles):
        probabilities = exact_probabilities(born_circuit(width, angles))
        # Keep log probabilities finite when an ideal outcome has zero weight.
        return -float(target @ np.log(np.clip(probabilities, 1e-12, 1)))

    # At pi/2, each conditional branch starts with equal probability for both outcomes.
    fit = minimize(
        loss, [pi / 2] * (len(target) - 1), method="L-BFGS-B",
        bounds=[(0.0, pi)] * (len(target) - 1),
        options={"gtol": 1e-10, "ftol": 1e-14, "maxiter": max_rounds},
    )
    if not fit.success:
        # L-BFGS-B can exhaust its line search near an optimum. Recheck the
        # circuit at the sqrt(ftol) scale in L1, never ignoring iteration limits.
        matches_target = (
            str(fit.message).startswith("ABNORMAL")
            and np.isfinite(fit.fun)
            and np.all(np.isfinite(fit.x))
            and np.abs(born_probabilities(born_circuit(width, fit.x)) - target).sum() <= 1e-7
        )
        if not matches_target:
            raise RuntimeError(f"QCBM fitting failed: {fit.message}")
    return tuple(map(float, fit.x)), float(fit.fun), int(fit.nfev)
