"""Construct Qiskit circuits and train the VQC parity classifier locally.

The implementation binds features and angles, computes the final-qubit
readout probability, and fits the angles by full-batch gradient descent.
The public wrapper handles device sampling and assigns labels.
"""

from math import cos, pi, radians, sin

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
    """Compute the odd parity of the independent RY bits before the CNOTs."""
    odd = 0.0
    flipped = False
    for feature, angle in zip(features, theta):
        # Center the feature at 90 degrees to preserve a fair split. Keep the
        # model rotation separate so large angles do not absorb the feature.
        centered = radians(90 - 180 * feature)
        bias = sin(centered) * cos(angle) - cos(centered) * sin(angle)
        # Track the rarer outcome, complementing parity for each inverted bit.
        if bias < 0:
            flipped = not flipped
            feature, angle = 1 - feature, -angle
        if abs(bias) <= 0.5:
            p = (1 - abs(bias)) / 2
        else:
            # Computing the amplitude directly avoids cancellation near p=0.
            a, b = pi * feature / 2, angle / 2
            p = (sin(a) * cos(b) + cos(a) * sin(b)) ** 2
        odd += (1 - 2 * odd) * p
    return 1 - odd if flipped else odd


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
