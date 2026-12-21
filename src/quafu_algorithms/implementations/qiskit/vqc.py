"""Construct Qiskit circuits and train the VQC parity classifier locally.

The implementation binds features and angles, computes the final-qubit
readout probability, and fits the angles by full-batch gradient descent.
The public wrapper handles device sampling and assigns labels.
"""

from math import cos, pi, prod, sin

import numpy as np
from qiskit import ClassicalRegister, QuantumCircuit

from ...execution.local import exact_probabilities


def classifier_circuit(features, theta, *, measure=False):
    """Encode features with RY gates, then accumulate parity in the last qubit."""
    width = len(theta)
    circuit = QuantumCircuit(width)
    for qubit, (feature, angle) in enumerate(zip(features, theta)):
        # Map the normalized feature to [0, pi] and add a trainable rotation.
        circuit.ry(pi * feature, qubit)
        circuit.ry(angle, qubit)
    for qubit in range(width - 1):
        circuit.cx(qubit, qubit + 1)
    if measure:
        circuit.add_register(ClassicalRegister(1, "c"))
        # The CNOT chain accumulates parity on the last qubit, read into c[0].
        circuit.measure(width - 1, 0)
    return circuit


def positive_probability(circuit):
    """Sum the exact probability of basis states whose final qubit is one."""

    probabilities = exact_probabilities(circuit)
    # The most significant basis bit represents the last qubit.
    return float(np.clip(probabilities[len(probabilities) // 2 :].sum(), 0, 1))


def parity_probability(features, theta):
    """Recheck near-half probabilities independently of statevector summation."""
    # The CNOT chain measures parity of independent RY bits, so its Z expectation
    # is the product of the individual biases. Center at x=1/2 for an exact tie
    # when an unbiased feature has zero model rotation.
    def bias(feature, angle):
        centered = pi * (0.5 - feature)
        return sin(centered) * cos(angle) - cos(centered) * sin(angle)

    return (1.0 - prod(bias(x, angle) for x, angle in zip(features, theta))) / 2


def train_classifier(rows, initial, *, steps, rate):
    """Return fitted angles and the initial and final mean squared losses."""
    theta = np.asarray(initial, dtype=float)
    features, labels = zip(*rows)

    def predictions(angles):
        return np.array([
            positive_probability(classifier_circuit(sample, angles)) for sample in features
        ])

    initial_probabilities = predictions(theta)
    residuals = initial_probabilities - labels
    initial_loss = float(np.mean(residuals**2))
    for _ in range(steps):
        gradient = np.empty(len(theta))
        # Perturb one trainable rotation at a time, leaving the encoded feature fixed.
        for index in range(len(theta)):
            plus, minus = theta.copy(), theta.copy()
            plus[index] += pi / 2
            minus[index] -= pi / 2
            # The 1/2 in the parameter-shift derivative cancels the 2 from squared error.
            gradient[index] = np.mean(residuals * (predictions(plus) - predictions(minus)))
        theta -= rate * gradient
        residuals = predictions(theta) - labels

    return tuple(map(float, theta)), initial_loss, float(np.mean(residuals**2))
